"""Audit the HF index against actual safetensors extents, shapes and trained biases."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct

DEFAULT_MODEL = Path("/home/giorgio/work/spark-tfq3-20261125/data/dfly2-b6")
WIDTH = {"U8": 1, "I8": 1, "F8_E8M0": 1, "BF16": 2, "F32": 4}


@dataclass(frozen=True)
class Entry:
    path: Path
    offset: int
    size: int
    dtype: str
    shape: tuple

    def read(self, size=None):
        with self.path.open("rb") as f:
            f.seek(self.offset)
            return f.read(self.size if size is None else min(self.size, size))


def shard_entries(path, validate=True):
    with path.open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        start = f.tell()
    header.pop("__metadata__", None)
    end = 0
    entries = {}
    for name, meta in sorted(header.items(), key=lambda p: p[1]["data_offsets"][0]):
        lo, hi = meta["data_offsets"]
        dtype, shape = meta["dtype"], tuple(meta["shape"])
        if validate and (lo != end or hi - lo != math.prod(shape) * WIDTH[dtype]):
            raise ValueError(f"{path}: inconsistent extent for {name}")
        entries[name] = Entry(path, start + lo, hi - lo, dtype, shape)
        end = hi
    if path.stat().st_size != start + end:
        raise ValueError(f"{path}: file length mismatch")
    return entries


def checkpoint(directory):
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    entries = {}
    for shard in sorted(set(weight_map.values())):
        group = shard_entries(directory / shard)
        if set(group) != {k for k, v in weight_map.items() if v == shard}:
            raise ValueError(f"{shard}: keys differ from index")
        entries.update(group)
    if sum(e.size for e in entries.values()) != index["metadata"]["total_size"]:
        raise ValueError("payload differs from index")
    return entries


def inspect(directory):
    entries = checkpoint(directory)
    sizes, counts = Counter(), Counter()
    for e in entries.values():
        sizes[e.dtype] += e.size
        counts[e.dtype] += 1
    print("dtype counts", dict(counts), "bytes", dict(sizes))
    print("tensors", len(entries), "payload", sum(sizes.values()), "physical",
          sum(p.stat().st_size for p in {e.path for e in entries.values()}))
    for layer in range(3):
        for proj in ("w1", "w2", "w3"):
            n, k = (5120, 2304) if proj == "w2" else (2304, 5120)
            for expert in range(128):
                key = f"model.layers.{layer}.ffn.experts.{expert}.{proj}"
                weight, scale = entries[key + ".weight"], entries[key + ".scale"]
                if (weight.dtype, weight.shape, scale.dtype, scale.shape) != (
                    "I8", (n, k // 2), "F8_E8M0", (n, k // 32)
                ):
                    raise ValueError(key)
                if expert == 0:
                    print(key, weight.shape, scale.shape, weight.read(4).hex(), scale.read(4).hex())
        gate = f"model.layers.{layer}.ffn.gate."
        a, b = (entries[gate + s].read() for s in ("bias", "bias_vl"))
        print(gate, "different fp32 values", sum(x != y for x, y in zip(
            struct.iter_unpack("<f", a), struct.iter_unpack("<f", b))))
    for name in ("block_gate_bias", "block_rel_bias"):
        e = entries["model.hidden_correction.attention." + name]
        values = struct.unpack("<1024f", e.read())
        print(name, "max_abs per column", [max(map(abs, values[j::16])) for j in range(16)])
        print(name, "nonzero heads", [sum(x != 0 for x in values[j::16]) for j in range(16)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, default=DEFAULT_MODEL, nargs="?")
    inspect(parser.parse_args().model)
