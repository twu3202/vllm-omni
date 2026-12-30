from pathlib import Path
import struct, json, numpy as np


def read(p):
    b = Path(p).read_bytes()
    offset = 8 + struct.unpack("<Q", b[:8])[0]
    h = json.loads(b[8:offset])

    def tensor(info):
        i, j = info["data_offsets"]
        if info["dtype"] == "I64":
            a = np.frombuffer(b[offset + i : offset + j], dtype="<i8")
        else:
            assert info["dtype"] == "BF16"
            a = (
                np.frombuffer(b[offset + i : offset + j], dtype="<u2").astype("<u4")
                << 16
            ).view("<f4")
        return a.reshape(info["shape"])

    return {k: tensor(v) for k, v in h.items()}


root = "results/"
a = read(root + "cpu_direct.safetensors")
b = read(root + "paired0.safetensors")
for k, x in a.items():
    y = b["direct_" + k]
    if k == "ids":
        print(
            "different rank lists",
            np.count_nonzero((x != y).any(axis=-1)),
            "/",
            x.shape[0] * x.shape[1],
        )
        print(
            "different top-k sets",
            np.count_nonzero((np.sort(x, axis=-1) != np.sort(y, axis=-1)).any(axis=-1)),
        )
    else:
        print(
            k,
            "equal",
            np.array_equal(x, y),
            "norm error",
            np.linalg.norm(x - y) / np.linalg.norm(y),
        )
