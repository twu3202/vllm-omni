"""Build just the authentic L2 shard. Keep the published tensor names and all dense bytes."""

import os, time, json, struct, sys, math, resource, hashlib, fcntl
from pathlib import Path
from fetch import root, sha, space, metas, log
import torch
from safetensors import safe_open

torch.set_num_threads(6)
torch.set_num_interop_threads(1)
name = "model-00004-of-00041.safetensors"
source = root / "raw" / name
target = root / "checkpoints" / name
index = "model.safetensors.index.json"
banks = ["block.layers.2.mlp.moe_mlp.W_gate_up", "block.layers.2.mlp.moe_mlp.W_down"]


def write(path, value):
    tmp = path.with_suffix(".partjson")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def header(path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        assert 0 < n < 100000
        return json.loads(f.read(n)), n + 8


def emit(fd, buf, pos):
    view = memoryview(buf).cast("B")
    while len(view):
        n = os.pwrite(fd, view, pos)
        assert n > 0
        view = view[n:]
        pos += n


def checkfile(path, h):
    with safe_open(path, framework="pt") as f:
        assert set(f.keys()) == set(h) - {"__metadata__"}
        for k in f.keys():
            assert f.get_slice(k).get_shape() == h[k]["shape"]


def make_index(folder, h):
    keys = {k: name for k in h if k != "__metadata__"}
    write(
        folder / index,
        dict(
            metadata=dict(
                total_size=sum(
                    h[k]["data_offsets"][1] - h[k]["data_offsets"][0] for k in keys
                )
            ),
            weight_map=keys,
        ),
    )


def build():
    start = time.monotonic()
    assert source.stat().st_size == metas[name]["size"]
    actual = sha(source)
    if actual != metas[name]["lfs"]["sha256"]:
        raise ValueError("input hash mismatch")
    log("source SHA-256 matched", actual)
    orig, inp = header(source)
    wm = json.loads((root / "src" / index).read_text())["weight_map"]
    assert set(orig) - {"__metadata__"} == {k for k, v in wm.items() if v == name}
    checkfile(source, orig)
    make_index(source.parent, orig)
    h = {}
    offset = 0

    def append(k, dtype, shape, total):
        nonlocal offset
        h[k] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + total])
        offset += total

    for k, t in orig.items():
        if k == "__metadata__":
            h[k] = t
            continue
        a, b = t["data_offsets"]
        if k in banks:
            assert (
                t["dtype"] == "BF16"
                and t["shape"][0] == 4096
                and b - a == 2 * math.prod(t["shape"])
            )
            append(k, "F8_E4M3", t["shape"], (b - a) // 2)
        else:
            append(k, t["dtype"], t["shape"], b - a)
    for k in banks:
        sh = orig[k]["shape"][:-1]
        append(k + "_scale", "F32", sh, 4 * math.prod(sh))
    header_bytes = json.dumps(h, separators=(",", ":")).encode()
    header_bytes += b" " * (-len(header_bytes) % 8)
    header_bytes = struct.pack("<Q", len(header_bytes)) + header_bytes
    base = len(header_bytes)
    size = base + offset
    space(size)
    part = target.with_suffix(".incomplete")
    assert not target.exists()
    sums = {}
    denses = {}
    with source.open("rb", buffering=0) as src, part.open("w+b", buffering=0) as out:
        fd = out.fileno()
        os.posix_fallocate(fd, 0, size)
        emit(fd, header_bytes, 0)
        for k, t in orig.items():
            if k == "__metadata__":
                continue
            a, b = t["data_offsets"]
            outstart = base + h[k]["data_offsets"][0]
            if k not in banks:
                dd = hashlib.sha256()
                for i in range(0, b - a, 16 << 20):
                    buf = os.pread(src.fileno(), min(16 << 20, b - a - i), inp + a + i)
                    dd.update(buf)
                    emit(fd, buf, outstart + i)
                denses[k] = dd.hexdigest()
                continue
            n, r, c = t["shape"]
            scstart = base + h[k + "_scale"]["data_offsets"][0]
            count = 16
            valsum = hashlib.sha256()
            scsum = hashlib.sha256()
            for i in range(0, n, count):
                if i % 256 == 0:
                    space()
                blob = bytearray(
                    os.pread(src.fileno(), count * r * c * 2, inp + a + i * r * c * 2)
                )
                x = (
                    torch.frombuffer(blob, dtype=torch.bfloat16)
                    .view(count, r, c)
                    .float()
                )
                s = x.abs().amax(-1).clamp_min_(1e-12).mul_(1.0 / 448)
                assert torch.isfinite(s).all() and (s > 0).all()
                q = x.div_(s.unsqueeze(-1)).clamp_(-448, 448).to(torch.float8_e4m3fn)
                qb = q.view(torch.uint8).numpy()
                sb = s.numpy()
                emit(fd, qb, outstart + i * r * c)
                emit(fd, sb, scstart + i * r * 4)
                valsum.update(qb)
                scsum.update(sb)
                del qb, sb, x, s, q, blob
                if (i + count) % 512 == 0:
                    log(k, i + count, "/", n, round(time.monotonic() - start, 2), "s")
            sums[k] = valsum.hexdigest()
            sums[k + "_scale"] = scsum.hexdigest()
        os.fdatasync(fd)
    assert part.stat().st_size == size
    checkfile(part, h)
    log("readback", size)
    complete_hash = hashlib.sha256()
    with part.open("rb") as f:
        assert f.read(base) == header_bytes
        complete_hash.update(header_bytes)
        for k, meta in h.items():
            if k == "__metadata__":
                continue
            a, b = meta["data_offsets"]
            assert f.tell() == a + base
            check = hashlib.sha256()
            while f.tell() < b + base:
                buf = f.read(min(16 << 20, b + base - f.tell()))
                assert buf
                complete_hash.update(buf)
                check.update(buf)
            assert check.hexdigest() == (sums | denses)[k], k
        assert not f.read(1)
    part.replace(target)
    make_index(target.parent, h)
    receipt = dict(
        name=name,
        revision=json.loads((root / "src/model.json").read_text())["sha"],
        layer=2,
        experts=4096,
        bf16_bytes=source.stat().st_size,
        fp8_bytes=size,
        input_sha256=actual,
        fp8_sha256=complete_hash.hexdigest(),
        dense_bytes_verified=len(denses),
        fp8_hash=sums,
        seconds=time.monotonic() - start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    write(root / "evidence/convert.json", receipt)
    log("PASS", json.dumps(receipt))


if __name__ == "__main__":
    with (root / "tmp/quant.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build()
