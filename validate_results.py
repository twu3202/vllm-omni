"""Check the saved SSD benchmark results with only the standard library."""

import hashlib, json, statistics, struct, sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")


def check_pairs(file):
    data = file.read_bytes()
    end = 8 + struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:end])

    def get(k):
        a, b = header[k]["data_offsets"]
        return header[k]["shape"], header[k]["dtype"], data[end + a : end + b]

    for field in ("ids", "routed", "layer_out", "hidden_in"):
        a, b = get("online_" + field), get("direct_" + field)
        assert a == b and len(a[2]) > 0
        if three:
            assert a == get("head_online_" + field)
        if field == "layer_out":
            assert a[0] == [19, 24576] and any(a[2])
        if field == "ids":
            assert a[0] == [16, 19, 8]
    return hashlib.sha256(data).hexdigest()


def getrows(file):
    return list(map(json.loads, file.read_text().splitlines()))


m = getrows(root / "measurements.jsonl")
assert m[-1]["kind"] == "pass"
three = any(r.get("mode") == "head_online" for r in m)
paths = ["online", "head_online", "direct"] if three else ["online", "direct"]
stats = {}
for key in ("all_weights_exact", "exact_forward"):
    subset = [r for r in m if r["kind"] == key]
    assert len(subset) == (4 if three and key == "all_weights_exact" else 2)
    if key == "all_weights_exact":
        assert all(r["tensors"] == 24 for r in subset)
    if key == "exact_forward":
        assert all(r["tokens"] == 19 for r in subset)
stats["pairs"] = {
    p.name: check_pairs(p)
    for p in (
        root / "paired0.safetensors",
        root / ("paired2.safetensors" if three else "paired3.safetensors"),
    )
}
for cold in [True, False]:
    modes = {}
    for mode in paths:
        rows = [
            r
            for r in m
            if r["kind"] == "load" and r["mode"] == mode and r["cold"] == cold
        ]
        assert len(rows) == ((3 if three else 4) if cold else 2)
        timings = [r["ms"] / 1000 for r in rows]
        io = [r["read_bytes"] / r["bytes"] for r in rows]
        cache = [r["resident_before"] / r["pages"] for r in rows]
        modes[mode] = {
            "n": len(rows),
            "min_s": min(timings),
            "max_s": max(timings),
            "median_s": statistics.median(timings),
            "all_s": timings,
            "read_fraction": io,
            "initial_cached_fraction": cache,
            "max_extra_bytes": max(r["extra_bytes"] for r in rows),
        }
    a = modes["online"]["median_s"]
    b = modes["direct"]["median_s"]
    modes["reduction_percent"] = 100 * (a - b) / a
    modes["speedup"] = a / b
    if three:
        c = modes["head_online"]["median_s"]
        modes["reduction_vs_head_online_percent"] = 100 * (c - b) / c
    stats["cold" if cold else "warm"] = modes
stats["readback_sha256"] = json.loads((root / "convert.json").read_text())["fp8_sha256"]
if (root / "sampling.json").exists():
    stats["sampling"] = json.loads((root / "sampling.json").read_text())["summary"]
assert all(
    v == 0 for mode in paths for v in stats["cold"][mode]["initial_cached_fraction"]
)
assert all(v > 0.98 for mode in paths for v in stats["cold"][mode]["read_fraction"])
assert all(
    x == 1 for mode in paths for x in stats["warm"][mode]["initial_cached_fraction"]
)
assert all(x == 0 for mode in paths for x in stats["warm"][mode]["read_fraction"])
assert len(set(stats["pairs"].values())) == 1
print(json.dumps(stats, indent=2))
