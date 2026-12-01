"""Compare all lane widths at TP2 sizes and native EAQ slices with dense3 unpack.

From dsv41_exl3_opt, with the parity and dense3 kernels built for the local GPU:
  nvcc -arch=sm_75 -O3 -std=c++17 parity.cu -o /tmp/pfd-parity
  nvcc -arch=sm_75 -O3 -std=c++17 --fatbin ../dsv41_dense3/dense3.cu -o /tmp/dense3-sm75.fatbin
  uv run --no-project -p 3.12 check_lanes.py /tmp/pfd-parity /tmp/dense3-sm75.fatbin EAQ_SHARD_DIR [V2.fatbin]
"""

import json
import struct
import subprocess
import sys
from pathlib import Path


# (K, N) after the loader slices the rank. wq_b and head use WK=8, the rest WK=4.
SHAPES = {
    "wq_a": (5120, 1280), "wq_b": (1280, 16384), "wkv": (5120, 512),
    "wo_a.slice.0": (4096, 1024), "wo_b": (4096, 5120), "head": (5120, 64640),
}
ROWS = [129, 256, 512, 1024, 1025]


def eaq_strips(shard, name, k, n):
    """Read the selected K rows and N columns in checkpoint order, then apply weights.strips."""
    with shard.open("rb") as f:
        header_size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_size))
        trellis, svh = (header[name + suffix] for suffix in (".trellis", ".svh"))
        kt, nt, w16 = trellis["shape"]
        assert name + ".mul1" in header and trellis["dtype"] == "I16" and svh["dtype"] == "F16"
        assert k <= kt * 16 and n <= nt * 16 and w16 % 8 == 0
        steps, blocks, block_bytes = k // 16, n // 128, 8 * w16 * 2
        words_size = steps * blocks * block_bytes
        data = bytearray(words_size + n * 2)
        for step in range(steps):
            f.seek(8 + header_size + trellis["data_offsets"][0] + step * nt * w16 * 2)
            row = memoryview(f.read(blocks * block_bytes))
            assert len(row) == blocks * block_bytes
            for block in range(blocks):
                dst = (block * steps + step) * block_bytes
                data[dst:dst + block_bytes] = row[block * block_bytes:(block + 1) * block_bytes]
        f.seek(8 + header_size + svh["data_offsets"][0])
        if f.readinto(memoryview(data)[words_size:]) != n * 2:
            raise EOFError(f"short read of {name}.svh")
        return w16 // 8, data


def main(parity, dense3, shards, candidate=None):
    def check(k2, k, n, data=None):
        image = ["--v2", candidate] if candidate else []
        args = [parity, dense3, k2, k, n, "stdin" if data is not None else "random", *image, *ROWS]
        subprocess.run(list(map(str, args)), input=data, check=True)

    real = [(1, "layers.0.attn." + name, k, n) for name, (k, n) in SHAPES.items() if name != "head"]
    real.append((38, "head", *SHAPES["head"]))
    # Complete the native width coverage with real K2=6,8,16 entries.
    real += [(1, "layers.0.ffn.experts.10.w1", 5120, 2304),
             (38, "mtp.0.attn.wq_b", 1280, 16384), (3, "layers.2.attn.indexer.wk", 512, 128)]
    for part, name, k, n in real:
        shard = Path(shards) / f"model-{part:05}-of-00039.safetensors"
        print(shard.name, name, flush=True)
        k2, data = eaq_strips(shard, name, k, n)
        check(k2, k, n, data)
        del data

    for name, (k, n) in SHAPES.items():
        for k2 in (6, 8, 10, 12, 16):
            print("random", name, flush=True)
            check(k2, k, n)


if __name__ == "__main__":
    main(*sys.argv[1:])
