"""Offline file helpers for the single-shard converter. Supply the source locally."""

import json, hashlib, time, shutil
from pathlib import Path

rev = "b2622a9d6c127c66ca73d28a73fdd7050f9e171c"
root = Path(__file__).resolve().parent.parent
model = json.loads((root / "src/model.json").read_text())
assert model["sha"] == rev and model["id"] == "sand-ai/MAGI-2"
metas = {m["rfilename"]: m for m in model["siblings"]}
G = 2**30
chunk = 32 << 20


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def space(n=0):
    if shutil.disk_usage(root).free < 64 * G + n:
        raise RuntimeError("SSD floor 64 GiB")
