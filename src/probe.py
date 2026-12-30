"""Imports and parity helpers shared by the whole-layer benchmark."""

import json, tempfile, torch, hashlib, os, sys
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from safetensors import safe_open
from safetensors.torch import save_file
import vllm_omni.diffusion.models.magi2.modeling as md
import vllm_omni.diffusion.models.magi2.weight_loading as wl
from vllm_omni.diffusion.models.magi2.pipeline import Magi2VideoPipeline
from tests.diffusion.models.magi2.test_magi2_model import (
    _tiny_config,
    _inputs,
    _oracle,
    _write_checkpoint,
)
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.models.magi2.configuration import Magi2MoEConfig
from torch import nn

torch.set_num_threads(1)
D = Path.cwd()
S = Path(os.environ.get("MAGI_SAMPLE_DIR", "."))
from vllm_omni.diffusion.data import DiffusionParallelConfig
from vllm_omni.quantization import build_quant_config
import importlib.util, time, statistics, contextlib

spec = importlib.util.spec_from_file_location(
    md.__package__ + ".baseline_modeling", D / "baseline_modeling.py"
)
baseline = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = baseline
spec.loader.exec_module(baseline)
assert (
    hashlib.sha256((D / "baseline_modeling.py").read_bytes()).hexdigest()
    == "8035a72a1c730c2415927262da84e35b72d36c1714fe45f7f670c3c51de3d236"
)
dev = "cuda" if "--gpu" in sys.argv else "cpu"
assert Path(md.__file__).resolve().is_relative_to(D / "repo")
P = "block.layers.1.mlp.moe_mlp."
K = ["W_gate_up", "W_down"]


def eq(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    )


def no_online():
    return patch.object(
        wl, "load_fp8_bank", side_effect=AssertionError("offline path requantized")
    )
