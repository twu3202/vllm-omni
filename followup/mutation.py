"""Show which plausible regressions the new test detects. CPU only."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import torch

from tests.diffusion.models.magi2.test_magi2_weights import (
    test_serialized_fp8_partially_padded_rank,
)
from vllm_omni.diffusion.models.magi2.modeling import Magi2MultiHeadMoE


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    saved = Magi2MultiHeadMoE.fit_rows
    for mode in (
        "good",
        "rotate scales",
        "bad virtual scale",
        "bad virtual weight",
        "mask last real zero",
    ):

        def modified(rows, size, local_name=""):
            z = saved(rows, size, local_name)
            if len(rows) == 24 and size == 36:
                if local_name.endswith("_scale"):
                    if mode == "rotate scales":
                        z[:24] = z[:24].roll(1, 0)
                    elif mode == "bad virtual scale":
                        z[-1, -1] = 1.0
                    elif mode == "mask last real zero":
                        z[23, -1] = z[23, -1].clamp_min(1e-12 / 448)
                elif (
                    local_name in ("W_gate_up", "W_down")
                    and mode == "bad virtual weight"
                ):
                    z.view(torch.uint8)[-1, -1, -1] = 1
            return z

        with patch.object(Magi2MultiHeadMoE, "fit_rows", staticmethod(modified)):
            for file_mode in (False, True):
                caught = None
                with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as mp:
                    try:
                        test_serialized_fp8_partially_padded_rank(
                            Path(folder), mp, file_mode
                        )
                    except (AssertionError, pytest.fail.Exception) as ex:
                        caught = ex
                if mode == "good":
                    assert caught is None, caught
                elif mode == "mask last real zero":
                    assert caught is not None and "DID NOT RAISE" in str(caught), caught
                else:
                    assert isinstance(caught, AssertionError) and "W_" in str(caught), (
                        caught
                    )
                print(
                    "PASS",
                    mode,
                    "indexed" if file_mode else "iterator",
                    str(caught)[:95],
                )
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    run()
