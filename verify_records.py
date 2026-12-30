"""Verify archived measurements and recompute CUDA parity using only Python's standard library."""

from pathlib import Path
import hashlib
import json
import math
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def compare(path, names, expected):
    raw = path.read_bytes()
    head = 8 + struct.unpack("<Q", raw[:8])[0]
    mapping = json.loads(raw[8:head])
    assert len(mapping) == len(names) * 4
    shapes = dict(
        hidden_in=("BF16", [19, 24576]),
        ids=("I64", [16, 19, 8]),
        routed=("BF16", [19, 8192]),
        layer_out=("BF16", [19, 24576]),
    )
    for name in names:
        for key, (dtype, shape) in shapes.items():
            entry = mapping[f"{name}_{key}"]
            assert (entry["dtype"], entry["shape"]) == (dtype, shape)
            a, b = entry["data_offsets"]
            buf = raw[head + a : head + b]
            assert len(buf) == math.prod(shape) * (8 if dtype == "I64" else 2)
            assert buf == expected.setdefault(key, buf), (path, name, key)
    ids = struct.unpack("<2432q", expected["ids"])
    assert all(0 <= v < 256 for v in ids)
    assert sum(len(set(ids[n : n + 152])) for n in range(0, len(ids), 152)) == 1391
    assert all(len(set(ids[n : n + 8])) == 8 for n in range(0, len(ids), 8))


def verify():
    if not __debug__:
        sys.exit("Run without -O to enable verification")
    manifest = read(ROOT / "revisions.json")
    source = read(ROOT / "src/model.json")
    assert source["sha"] == manifest["revision"]
    assert source["siblings"][0]["lfs"]["sha256"] == manifest["original_sha256"]
    for path, sha in manifest["harness_hashes"].items():
        assert digest(ROOT / path) == sha, path
    for entry in (ROOT / "SHA256SUMS").read_text().splitlines():
        value, name = entry.split("  ", 1)
        assert (ROOT / name).resolve().is_relative_to(ROOT)
        assert digest(ROOT / name) == value, name
    followup = read(ROOT / "followup/checks.json")
    assert (
        followup["production_sources_unchanged_since"]
        == manifest["head_online_and_serialized"]
    )
    assert (
        followup["cpu_tests"]["passed"] == 255
        and followup["cpu_tests"]["exit_code"] == 0
    )
    assert len(followup["fault_injection"]) == 10 and followup["cuda_exit_code"] == 0
    probe = followup["cuda_probe"]
    assert (probe["physical_gpus"], probe["rounds"], probe["blocks"]) == (1, 3, 2)
    assert [r["rank"] for r in probe["ranks"]] == [0, 1, 2]
    for rank in probe["ranks"]:
        assert (
            rank["pinned_host"]
            and rank["restore_exact"]
            and len(rank["outputs_sha256"]) == 6
        )
    signals = {}
    for folder, names, reps in [
        ("three_way", ("online", "head_online", "direct"), 3),
        ("results", ("online", "direct"), 4),
    ]:
        base = ROOT / folder
        records = [
            json.loads(line)
            for line in (base / "measurements.jsonl").read_text().splitlines()
        ]
        out = subprocess.check_output(
            [sys.executable, str(ROOT / "validate_results.py"), str(base)]
        )
        stats = json.loads(out)
        assert stats == read(base / "summary.json")
        conv = read(base / "convert.json")
        assert conv["fp8_sha256"] == manifest["fp8_sha256"]
        assert conv["input_sha256"] == manifest["original_sha256"]
        assert (records[0]["device"], records[0]["version"], records[0]["seed"]) == (
            "cuda",
            manifest["torch"],
            20261229,
        )
        loads = [r for r in records if r["kind"] == "load"]
        for r in loads:
            key = "fp8_bytes" if r["mode"] == "direct" else "bf16_bytes"
            assert r["bytes"] == conv[key] and r["pages"] == math.ceil(
                r["bytes"] / 4096
            )
            assert r["resident_before"] == (0 if r["cold"] else r["pages"])
            assert r["resident_after"] == r["pages"]
            assert r["read_bytes"] >= r["bytes"] if r["cold"] else r["read_bytes"] == 0
        for rep in range(reps):
            trial = [r for r in loads if r["rep"] == rep]
            assert sorted(r["mode"] for r in trial if r["cold"]) == sorted(names)
            assert sorted(r["mode"] for r in trial if not r["cold"]) == (
                sorted(names) if rep < 2 else []
            )
        checks = [r for r in records if r["kind"] == "all_weights_exact"]
        assert len(checks) == (len(names) - 1) * 2
        assert all((r["tensors"], r["bytes"]) == (24, 13705004480) for r in checks)
        for name in names[:-1]:
            assert sum(r.get("source", "online") == name for r in checks) == 2
        forwards = [r for r in records if r["kind"] == "exact_forward"]
        assert [r["rep"] for r in forwards] == [0, reps - 1]
        for row in forwards:
            assert row["tokens"] == 19 and row["experts_used"] == 1391
            compare(base / f"paired{row['rep']}.safetensors", names, signals)
        print(
            folder,
            len(loads),
            "measured loads,",
            len(checks),
            "whole-state checks, 2 paired forwards",
        )
        for group in ("cold", "warm"):
            summary = stats[group]
            print(group, {k: round(summary[k]["median_s"], 5) for k in names})
            if "head_online" in names:
                a, b = summary["head_online"]["median_s"], summary["direct"]["median_s"]
                print("same-head time reduction", round(100 * (a - b) / a, 4), "%")
    print("All saved inputs, IDs, routed outputs and layer outputs matched exactly.")
    print("Unique experts exercised by each forward, counted separately per head: 1391")


if __name__ == "__main__":
    verify()
