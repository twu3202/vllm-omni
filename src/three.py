"""Single complete layer of the released model. SSD index -> all weights -> CUDA sync."""

import contextlib, ctypes, gc, hashlib, json, mmap, os, time, sys, math, statistics, resource
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import verify
import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file
from probe import (
    md,
    wl,
    baseline,
    DiffusionParallelConfig,
    build_quant_config,
    _inputs,
    no_online,
    eq,
)
from vllm_omni.diffusion.models.magi2.configuration import MAGI2_CONFIG
from vllm_omni.diffusion.models.magi2.pipeline import _DENSE_WEIGHT_PATTERNS
from fnmatch import fnmatchcase

root = Path(os.environ["SSD_ROOT"])
device = "cuda" if "--gpu" in sys.argv else "cpu"
filename = "model-00004-of-00041.safetensors"
modes = {
    "online": root / "raw",
    "head_online": root / "raw",
    "direct": root / "checkpoints",
}
destination = root / "runs" / os.environ.get("LABEL", device)
destination.mkdir(exist_ok=True)


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def record(kind, **obj):
    value = dict(kind=kind, at=time.time(), **obj)
    s = json.dumps(value, allow_nan=False)
    with (destination / "measurements.jsonl").open("a") as f:
        f.write(s + "\n")
        f.flush()
        os.fsync(f.fileno())
    log(kind, s)


def getio():
    return {
        x.split(":")[0]: int(x.split()[1])
        for x in Path("/proc/self/io").read_text().splitlines()
    }


def resident(path):
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mm:
        n = math.ceil(len(mm) / mmap.PAGESIZE)
        bitmap = ctypes.create_string_buffer(n)
        address = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        libc = ctypes.CDLL(None, use_errno=True)
        if (
            libc.mincore(ctypes.c_void_p(address), ctypes.c_size_t(len(mm)), bitmap)
            != 0
        ):
            raise OSError(ctypes.get_errno())
        return n - bitmap.raw.count(b"\0"), n


def prepare(path, cold):
    if cold:
        for attempt in range(5):
            with path.open("rb") as f:
                os.fsync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            time.sleep(0.12)
            pages, n = resident(path)
            if pages == 0:
                break
            time.sleep(0.3)
    return resident(path)


def create(mode):
    platform = baseline if mode == "online" else md
    offline = mode == "direct"
    cfg = MAGI2_CONFIG
    cfg = replace(
        cfg, moe=replace(cfg.moe, online_fp8=not offline, offline_fp8_rowwise=offline)
    )
    cfg.validate()
    if offline:
        spec = build_quant_config(
            {"method": "fp8", "is_checkpoint_fp8_serialized": True}
        )
        od = SimpleNamespace(
            quantization_config=spec,
            parallel_config=DiffusionParallelConfig(data_parallel_size=1),
        )
        with (
            patch.object(wl.current_omni_platform, "is_cuda", return_value=True)
            if device == "cpu"
            else contextlib.nullcontext()
        ):
            wl.validate_base_weights(od)
            assert wl._quantization_mode(spec) == (None, "fp8_rowwise")
    obj = platform.Magi2Transformer.__new__(platform.Magi2Transformer)
    nn.Module.__init__(obj)
    obj.config = cfg
    obj.layout = platform.BaseParallel.resolve(platform.get_magi2_ulysses_group(), None)
    obj.block = nn.Module()
    with torch.device(device):
        layer = platform.Magi2TransformerLayer(cfg, 2, obj.layout)
    obj.block.layers = nn.ModuleDict({"2": layer})
    obj.requires_grad_(False).eval()
    state = obj.state_dict()
    assert set(state) == set(
        json.loads((modes[mode] / md.CHECKPOINT_INDEX_FILE).read_text())["weight_map"]
    )
    assert layer.mlp.moe_mlp.W_gate_up.shape == (4096, 4096, 512)
    assert layer.mlp.moe_mlp.W_down.shape == (4096, 512, 2048)
    assert layer.mlp.moe_mlp.top_k == 8
    return obj


def dense(path):
    with safe_open(path, framework="pt") as h:
        for name in h.keys():
            if any(fnmatchcase(name, p) for p in _DENSE_WEIGHT_PATTERNS):
                yield name, h.get_tensor(name)


def sync():
    if device == "cuda":
        torch.cuda.synchronize()


def load(net, mode, cold, rep):
    folder = modes[mode]
    path = folder / filename
    sync()
    before, n = prepare(path, cold)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        vram = torch.cuda.memory_allocated()
    with no_online() if mode == "direct" else contextlib.nullcontext():
        io = getio()
        t = time.perf_counter_ns()
        loaded = net.load_weights(dense(path), expert_checkpoint_dir=str(folder))
        sync()
        elapsed = (time.perf_counter_ns() - t) / 1e6
        physical = getio()["read_bytes"] - io["read_bytes"]
        delta = (torch.cuda.max_memory_allocated() - vram) if device == "cuda" else None
    assert loaded == set(net.state_dict())
    after, _ = resident(path)
    record(
        "load",
        mode=mode,
        cold=cold,
        rep=rep,
        ms=elapsed,
        bytes=path.stat().st_size,
        read_bytes=physical,
        pages=n,
        resident_before=before,
        resident_after=after,
        allocated_before=vram if device == "cuda" else None,
        extra_bytes=delta,
        tensors=len(loaded),
    )


def runlayer(net):
    layer = net.block.layers["2"]
    _, _, coords, modality, _, valid = _inputs(
        padding=0, video_rows=8, audio_rows=4, text_rows=4
    )
    coords = coords.to(device)
    modality = modality.to(device)
    ctx = md.ForwardContext(modality, valid, [valid], 8)
    rope = md.Magi2FourierRope(net.config.rope_dim, net.config.use_multimodal_rope).to(
        device
    )(coords)
    x = (
        torch.randn(
            valid,
            net.config.virtual_width,
            generator=torch.Generator().manual_seed(20261229),
        )
        .bfloat16()
        .to(device)
    )
    signals = {}

    def routing(m, args, y):
        signals["routed"] = y.detach().clone()
        heads = args[0].view(valid, 16, 512)
        signals["ids"] = m._route(heads)[1].detach().clone()

    handle = layer.mlp.moe_mlp.register_forward_hook(routing)
    try:
        sync()
        t = time.perf_counter()
        y = layer(x, rope, ctx)
        sync()
        seconds = time.perf_counter() - t
    finally:
        handle.remove()
    assert torch.isfinite(y).all() and y.abs().max() > 0
    assert torch.isfinite(signals["routed"]).all() and signals["routed"].abs().max() > 0
    ids = signals["ids"]
    distinct = sum(len(torch.unique(i)) for i in ids)
    log(
        "forward",
        valid,
        tuple(y.shape),
        "nonempty routes",
        distinct,
        "elapsed",
        round(seconds, 4),
    )
    return dict(
        hidden_in=x.contiguous().cpu(),
        layer_out=y.contiguous().cpu(),
        **{k: v.contiguous().cpu() for k, v in signals.items()},
    )


def compare(a, b, source):
    compared = 0
    for name, data in b.state_dict().items():
        other = a.get_buffer(name) if name.endswith("_scale") else a.state_dict()[name]
        assert data.shape == other.shape and data.dtype == other.dtype
        x = data.view(torch.uint8).view(-1)
        y = other.view(torch.uint8).view(-1)
        counts = torch.zeros((), device=device, dtype=torch.int64)
        for i in range(0, x.numel(), 1 << 26):
            span = slice(i, i + (1 << 26))
            counts.add_(torch.count_nonzero(x[span] != y[span]))
        different = counts.item()
        if different:
            record("different", key=name, count=different)
        assert not different, (name, different)
        compared += x.numel()
    record(
        "all_weights_exact", source=source, bytes=compared, tensors=len(b.state_dict())
    )


@torch.no_grad()
def main():
    is_gpu = device == "cuda"
    if is_gpu:
        assert (
            wl.current_omni_platform.is_cuda()
            and torch.cuda.get_device_capability() == (8, 9)
        )
        log("DEVICE", torch.cuda.get_device_name(), torch.cuda.mem_get_info())
    else:
        torch.set_num_threads(5)
    torch.use_deterministic_algorithms(True, warn_only=True)
    record(
        "start",
        device=device,
        version=torch.__version__,
        threads=torch.get_num_threads(),
        seed=20261229,
    )
    if not is_gpu:
        net = create("direct")
        load(net, "direct", True, 0)
        vals = runlayer(net)
        save_file(vals, destination / "cpu_direct.safetensors")
        record("pass", peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return
    nets = {mode: create(mode) for mode in modes}
    # Exercise the real CUDA conversion and device transfer before measuring.
    inp = torch.randn(4, 4096, 512, device=device, dtype=torch.bfloat16)
    q = torch.empty_like(inp, dtype=torch.float8_e4m3fn)
    wl.load_fp8_bank(
        q, torch.empty(q.shape[:-1], dtype=torch.float32, device=device), inp
    )
    q.copy_(q.cpu())
    del q, inp
    sync()
    for rep in range(3):
        choices = list(modes)
        order = choices[rep:] + choices[:rep]
        for mode in order:
            load(nets[mode], mode, True, rep)
            if rep < 2:
                load(nets[mode], mode, False, rep)
        if rep in (0, 2):
            for source in ["online", "head_online"]:
                compare(nets[source], nets["direct"], source)
            outs = {k: runlayer(v) for k, v in nets.items()}
            for k, v in outs["online"].items():
                assert eq(v, outs["direct"][k]) and eq(v, outs["head_online"][k]), k
            save_file(
                {
                    mode + "_" + k: v
                    for mode, state in outs.items()
                    for k, v in state.items()
                },
                destination / f"paired{rep}.safetensors",
            )
            record(
                "exact_forward",
                rep=rep,
                outputs=list(outs["direct"]),
                tokens=outs["direct"]["hidden_in"].size(0),
                experts_used=sum(len(torch.unique(i)) for i in outs["direct"]["ids"]),
            )
    record("pass", peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    main()
