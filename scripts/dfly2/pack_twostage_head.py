"""Pack contiguous TP2 draft head shards. Only the release BF16 head is needed.

INT2 stores four consecutive indices per byte, least significant first.
INT3 stores eight indices as a little-endian 24-bit packet, split into an
aligned low U16 and high U8 planes for vectorized device loads. Each index
decodes to (2 * index - (2**bits - 1)) * FP16 scale. Stage two is row-major.
"""

import argparse
import json
import struct
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from hc_w8a16 import pack_int8
from inspect_checkpoint import shard_entries

RELEASE = Path("/mnt/truenas_nfs/models/deepseek-v41-flash-1017-release/model-00043-of-00048.safetensors")
HIDDEN, LOCAL = 5120, 64640
GROUP = {2: 64, 3: 32}
MAGNITUDES = struct.unpack("<32768f", b"".join(struct.pack("<I", i << 16) for i in range(32768)))
CLEAR_SIGN = bytes(i & 127 for i in range(256))


@lru_cache(maxsize=128)
def scale_table(bits, peak):
    if peak >= 0x7F80:
        raise ValueError("nonfinite head weight")
    limit = (1 << bits) - 1
    # Fixed clipping, independent of prompts. Keep the midrise levels symmetric.
    raw = MAGNITUDES[peak] * (0.7 if bits == 2 else 0.9) / limit
    half = struct.pack("<e", max(2**-24, raw) if peak else 0)
    (scale,) = struct.unpack("<e", half)
    bounds = [bisect_left(MAGNITUDES, scale * i, 0, 0x7F80) for i in range(2, limit, 2)]
    starts, ends = [0] + bounds, bounds + [32768]
    positive = b"".join(
        bytes([(limit + 1) // 2 + i]) * (hi - lo) for i, (lo, hi) in enumerate(zip(starts, ends))
    )
    return half, positive + positive.translate(bytes((limit - i) % 256 for i in range(256)))


def planes(data, bits):
    group = GROUP[bits]
    if len(data) % (2 * group):
        raise ValueError("incomplete quantization group")
    mag = bytearray(data)
    mag[1::2] = mag[1::2].translate(CLEAR_SIGN)
    codes, scales = bytearray(), bytearray()
    fmt = f"<{group}H"
    for words, magnitudes in zip(struct.iter_unpack(fmt, data), struct.iter_unpack(fmt, mag)):
        scale, table = scale_table(bits, max(magnitudes))
        scales.extend(scale)
        codes.extend(map(table.__getitem__, words))
    if bits == 2:
        lanes = [int.from_bytes(codes[i::4], "little") for i in range(4)]
        low = sum(v << (2 * i) for i, v in enumerate(lanes)).to_bytes(len(codes) // 4, "little")
        return low, b"", scales
    low, high = pack_triplets(codes)
    return low, high, scales


def pack_triplets(codes):
    # Compose every third byte in parallel. Mask before crossing a byte
    # boundary so neighboring packets cannot contribute to one another.
    n = len(codes) // 8
    ones = int.from_bytes(b"\x01" * n, "little")
    a, b, c, d, e, f, g, h = (int.from_bytes(codes[i::8], "little") for i in range(8))
    low = bytearray(2 * n)
    low[::2] = (a | b << 3 | (c & (3 * ones)) << 6).to_bytes(n, "little")
    low[1::2] = ((c & (4 * ones)) >> 2 | d << 1 | e << 4 | (f & ones) << 7).to_bytes(n, "little")
    high = ((f & (6 * ones)) >> 1 | g << 2 | h << 5).to_bytes(n, "little")
    return low, high


def layout(bits, stage2, rows, width):
    fields = [("low", "U8", [rows, width // 4], 1), ("scale", "F16", [rows, width // GROUP[bits]], 2)]
    if bits == 3:
        fields.append(("high", "U8", [rows, width // 8], 1))
    fields.append(("rescore", "I8" if stage2 == "w8" else "BF16", [rows, width], 1 if stage2 == "w8" else 2))
    if stage2 == "w8":
        fields.append(("rescale", "F32", [rows, width // 128], 4))
    return fields


def pack(head, rescore_head, out, bits, k, stage2, rows=LOCAL, width=HIDDEN):
    entries = [shard_entries(path, validate=False)["head.weight"] for path in (head, rescore_head)]
    if any((e.dtype, e.shape, e.size) != ("BF16", (2 * rows, width), 4 * rows * width) for e in entries):
        raise ValueError("unexpected TP2 source head")
    if width % 128 or k not in (16, 32, 64) or stage2 not in ("bf16", "w8"):
        raise ValueError("unsupported head format")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp, head.open("rb") as src, rescore_head.open("rb") as exact:
        src.seek(entries[0].offset)
        exact.seek(entries[1].offset)
        pair_id = uuid4().hex
        for rank in range(2):
            header = {
                "__metadata__": {
                    "format": "dfly2-twostage-v1",
                    "rank": str(rank),
                    "bits": str(bits),
                    "k": str(k),
                    "stage2": stage2,
                    "pair_id": pair_id,
                }
            }
            pos, offsets = 0, {}
            for name, dtype, shape, size in layout(bits, stage2, rows, width):
                end = pos + shape[0] * shape[1] * size
                header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, end]}
                offsets[name] = pos
                pos = end
            encoded = json.dumps(header, separators=(",", ":")).encode()
            encoded += b" " * (-len(encoded) % 8)
            with (Path(temp) / f"head_rank{rank}.safetensors").open("wb") as f:
                f.write(struct.pack("<Q", len(encoded)) + encoded)
                base = f.tell()
                for lo in range(0, rows, 256):
                    count = min(256, rows - lo)
                    raw = src.read(2 * width * count)
                    fine = exact.read(2 * width * count)
                    if len(raw) != 2 * width * count or len(fine) != len(raw):
                        raise ValueError("short source shard")
                    low, high, scales = planes(raw, bits)
                    pieces = {"low": low, "scale": scales, "rescore": fine}
                    if bits == 3:
                        pieces["high"] = high
                    if stage2 == "w8":
                        pieces["rescore"], pieces["rescale"] = pack_int8(fine, (count, width), 128)
                    for name, value in pieces.items():
                        f.seek(base + offsets[name] + lo * (len(value) // count))
                        f.write(value)
        for path in Path(temp).iterdir():
            path.replace(out / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, default=RELEASE)
    parser.add_argument("--rescore-head", type=Path, help="optional BF16 reconstruction of the serving head")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bits", type=int, choices=GROUP, required=True)
    parser.add_argument("--k", type=int, choices=(16, 32, 64), required=True)
    parser.add_argument("--stage2", choices=("bf16", "w8"), required=True)
    args = parser.parse_args()
    pack(args.head, args.rescore_head or args.head, args.out, args.bits, args.k, args.stage2)
