"""Three Gloo workers share one CUDA device. Check two FP8 MoE blocks with real DLO.

Gloo moves only host activations. Expert weights are loaded per rank from the
indexed shards, then streamed by the native offload backend. This probes local
CUDA expert execution, not distributed attention, NCCL or multi-GPU serving.
"""

import json
import os
import tempfile
import hashlib
from pathlib import Path
from datetime import timedelta
from unittest.mock import patch
from dataclasses import replace
import torch
from torch import nn
from torch import distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file

from tests.diffusion.models.magi2.test_magi2_model import (
    _oracle,
    _tiny_config,
    _write_checkpoint,
)
from tests.diffusion.models.magi2.test_magi2_weights import (
    _config,
    _serialized_fp8_config,
    _check_mmap_fallback,
)
from vllm_omni.diffusion.models.magi2 import modeling as md, weight_loading as wl
from vllm_omni.diffusion.models.magi2.parallel import (
    Magi2ParallelGroup,
    ep_dispatch,
    ep_undispatch,
)
from vllm_omni.diffusion.component_staging import OffloadPlan
from vllm_omni.diffusion.data import DiffusionParallelConfig
from vllm_omni.diffusion.offloader.base import OffloadConfig, OffloadStrategy
from vllm_omni.diffusion.offloader.distributed_layerwise_backend import (
    DistributedLayerwiseOffloadBackend,
)
from vllm_omni.quantization.fp8_config import DiffusionFp8Config

sizes = [5, 7, 9]
device = torch.device("cuda:0")


def config():
    tiny = _tiny_config()
    return replace(
        tiny, moe=replace(tiny.moe, num_heads=16, split_merge_intermediate_size=128)
    )


def check_same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(
        a.detach().cpu().contiguous().view(torch.uint8),
        b.detach().cpu().contiguous().view(torch.uint8),
    )


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(0)


class Routed(nn.Module):
    def __init__(self, expert):
        super().__init__()
        self.expert = expert
        self.cpu_expected = {
            k: t.detach().clone() for k, t in expert.state_dict().items()
        }
        self.calls = 0

    def forward(self, x):
        state = self.expert.state_dict()
        assert state.keys() == self.cpu_expected.keys()
        for name, t in state.items():
            assert t.is_cuda
            check_same(t, self.cpu_expected[name])
        self.calls += 1
        return self.expert._local_experts(x)


class Pipeline(nn.Module):
    _dit_modules = ["transformer"]
    _offload_plan = OffloadPlan(block_attrs={"transformer": ("blocks",)})

    def __init__(self, blocks):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.blocks = blocks


@torch.no_grad()
def worker(rank, folder):
    configure()
    base = Path(folder)
    print("worker-pid", rank, os.getpid(), flush=True)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=len(sizes),
        init_method=(base / "rdzv").as_uri(),
        timeout=timedelta(seconds=100),
    )
    try:
        group = Magi2ParallelGroup(dist.group.WORLD, len(sizes), rank)
        od = _serialized_fp8_config()
        od.parallel_config = DiffusionParallelConfig(
            data_parallel_size=1, ulysses_degree=3, ulysses_mode="advanced_uaa"
        )
        od.enable_distributed_layerwise_offload = True
        od.dlo_use_allgather = False
        with patch.object(md, "get_magi2_ulysses_group", return_value=group):
            wl.validate_base_weights(od)
            model = wl.build_base_transformer(config(), od).requires_grad_(False).eval()
        _check_mmap_fallback(base, model, "serialized FP8 expert scales")
        dense = load_file(base / "dense.safetensors")
        with patch.object(
            wl,
            "load_fp8_bank",
            side_effect=AssertionError("unexpected online conversion"),
        ):
            model.load_weights(dense.items(), expert_checkpoint_dir=str(base / "base"))
        blocks = nn.ModuleList([Routed(model.layers[i].mlp.moe_mlp) for i in (1, 2)])
        pipe = Pipeline(blocks).eval().requires_grad_(False)
        backend = DistributedLayerwiseOffloadBackend(
            OffloadConfig(
                strategy=OffloadStrategy.DISTRIBUTED_LAYER_WISE,
                pin_cpu_memory=True,
                dlo_use_allgather=False,
            ),
            device,
        )
        ref = load_file(base / "expected.safetensors")
        offset = sum(sizes[:rank])
        part = slice(offset, offset + sizes[rank])
        backend.enable(pipe)
        hashes = []
        try:
            hooks = [h for group_hooks in backend._all_hook_groups for h in group_hooks]
            assert len(hooks) == 2 and all(
                h.dp_size == 1 and not h.rank_local_mmap for h in hooks
            )
            for hook in hooks:
                assert hook.cpu_shards and all(
                    t.is_pinned() for t in hook.cpu_shards.values()
                )
                assert {torch.float8_e4m3fn, torch.float32} <= set(hook.cpu_shards)
            for repeat in range(3):
                for i, b in enumerate(blocks):
                    source = ref[f"input_{repeat}_{i}"][part]
                    padded = torch.cat(
                        (source, torch.zeros((len(source), 2, 8), dtype=source.dtype)),
                        1,
                    )
                    dispatched = ep_dispatch(padded.float(), group, sizes)
                    out = b(dispatched.to(device, dtype=torch.bfloat16))
                    if rank == 2:
                        assert not torch.count_nonzero(out[:, 4:]).item()
                    gathered = ep_undispatch(out.float().cpu(), group, sizes)[
                        :, :16
                    ].bfloat16()
                    expected = ref[f"expected_{repeat}_{i}"][part]
                    check_same(gathered, expected)
                    hashes.append(
                        hashlib.sha256(
                            gathered.contiguous().view(torch.uint8).numpy()
                        ).hexdigest()
                    )
            torch.cuda.synchronize()
            assert [b.calls for b in blocks] == [3, 3]
        finally:
            backend.disable()
        for b in blocks:
            for key, original in b.cpu_expected.items():
                restored = b.expert.state_dict()[key]
                assert restored.device.type == "cpu"
                check_same(restored, original)
        payload = dict(
            rank=rank,
            rank_rows=sizes[rank],
            head_start=rank * 6,
            real_heads=min(6, 16 - 6 * rank),
            padded_heads=2 if rank == 2 else 0,
            pinned_host=True,
            restore_exact=True,
            outputs_sha256=hashes,
        )
        (base / f"rank{rank}.json").write_text(json.dumps(payload))
        dist.barrier()
    finally:
        dist.destroy_process_group()


@torch.no_grad()
def main():
    configure()
    print("reference", torch.cuda.get_device_name(), flush=True)
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        (base / "base").mkdir()
        cfg = config()
        source = _oracle(cfg).state_dict()
        online = (
            wl.build_base_transformer(
                cfg, _config(quantization_config=DiffusionFp8Config())
            )
            .to(device)
            .eval()
        )
        online.load_weights(source.items())
        state = {k: t.cpu() for k, t in online.state_dict().items()}
        for n in online.expert_weight_names():
            state[n + "_scale"] = online.get_buffer(n + "_scale").cpu()
        _write_checkpoint(state, str(base / "base"))
        dense = {
            k: t for k, t in source.items() if k not in online.expert_weight_names()
        }
        save_file(dense, base / "dense.safetensors")
        ref = {}
        rng = torch.Generator().manual_seed(20261230)
        for rep in range(3):
            for i, index in enumerate((1, 2)):
                x = torch.randn((sum(sizes), 16, 8), generator=rng).bfloat16()
                y = online.layers[index].mlp.moe_mlp._local_experts(x.cuda()).cpu()
                assert torch.isfinite(y).all() and y.abs().max() > 0
                ref[f"input_{rep}_{i}"] = x
                ref[f"expected_{rep}_{i}"] = y
        save_file(ref, base / "expected.safetensors")
        del online
        print("single-rank online oracle ready", flush=True)
        mp.spawn(worker, args=(str(base),), nprocs=3, join=True)
        rows = [json.loads((base / f"rank{r}.json").read_text()) for r in range(3)]
        print(
            "PASS_DLO",
            json.dumps(
                dict(
                    transport="Gloo CPU activations",
                    physical_gpus=1,
                    cuda_fp8_rank_local=True,
                    rounds=3,
                    blocks=2,
                    ranks=rows,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
