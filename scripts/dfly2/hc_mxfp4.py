"""OCP MXFP4 conversion of little-endian BF16 matrix rows (32 weights per scale)."""
import math
import struct
from bisect import bisect_left, bisect_right
from functools import lru_cache

MLP = ("gate_proj", "up_proj", "down_proj")
ATTN = ("wq_b", "wo_a", "wo_b", "q_in", "kv_in")
HC = MLP + ATTN


def weight_key(name):
    if name not in HC:
        raise ValueError(f"unknown correction projection: {name}")
    prefix = "attention." if name in ATTN else ""
    return "model.hidden_correction." + prefix + name + ".weight"


@lru_cache(maxsize=1)
def _bf16_magnitudes():
    return tuple(struct.unpack("<f", struct.pack("<I", i << 16))[0] for i in range(0x7f80))


@lru_cache(maxsize=255)
def _nibbles(scale):
    # Boundaries are exact in FP64, including those below the BF16 normal range.
    # At a midpoint choose the E2M1 code with a zero low bit.
    start = 0
    positive = bytearray()
    for code, mid in enumerate((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)):
        search = bisect_left if code % 2 else bisect_right
        end = search(_bf16_magnitudes(), math.ldexp(mid, scale - 127))
        positive.extend(bytes([code]) * (end - start))
        start = end
    positive.extend(b"\x07" * (32768 - start))
    return positive + positive.translate(bytes.maketrans(bytes(range(8)), bytes(range(8, 16))))


def quantize_bf16(data, shape):
    """Return row-major E2M1 code bytes (even K low) and biased E8M0 scales."""
    n, k = shape
    if k <= 0 or k % 32 or len(data) != n * k * 2:
        raise ValueError(f"expected BF16 [N,K] with K divisible by 32, got {shape}")
    codes = bytearray(n * k // 2)
    scales = bytearray(n * k // 32)
    for group, words in enumerate(struct.iter_unpack("<32H", data)):
        peak = max(w & 0x7fff for w in words)
        if peak >= 0x7f80:
            raise ValueError(f"non-finite BF16 weight in block {group}")
        # floor(log2(amax)) - floor(log2(6)), clamped to UE8M0's minimum.
        scale = scales[group] = max(0, (peak >> 7) - 2)
        lut = _nibbles(scale)
        offset = group * 16
        for i in range(16):
            codes[offset + i] = lut[words[2*i]] | (lut[words[2*i+1]] << 4)
    return codes, scales
