"""Measure serial draft agreement with F32-scaled INT8 and E4M3 dense weights."""
import argparse
import json
import struct
from bisect import bisect_left, bisect_right
from collections import ChainMap
from functools import lru_cache
from pathlib import Path

from hc_mxfp4 import HC, _bf16_magnitudes, weight_key
from inspect_checkpoint import DEFAULT_MODEL

HC_KEYS = tuple(map(weight_key, HC))
BACKBONE_KEYS = tuple(
    f"model.layers.{layer}.{proj}.weight"
    for layer in range(3)
    for proj in ("attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b",
                 "ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2")
)


@lru_cache(maxsize=256)
def _int8_codes(peak):
    # BF16 magnitudes are sorted by their unsigned encoding. Partition this
    # space at the 127 half-integer thresholds, choosing even codes on ties.
    values = _bf16_magnitudes()
    table = bytearray()
    for code in range(127):
        bisect = bisect_left if code % 2 else bisect_right
        end = bisect(values, values[peak] * (code + .5) / 127)
        table.extend(bytes([code]) * (end - len(table)))
    table.extend(b"\x7f" * (32768 - len(table)))
    return table + table.translate(bytes((-i) % 256 for i in range(256)))


def pack_int8(data, shape, group):
    n, k = shape
    width = group or k
    if group not in (0, 32, 128) or min(n, k) <= 0 or k % width or len(data) != 2 * n * k:
        raise ValueError(f"invalid BF16 matrix {shape} for group {group}")
    codes, scales = bytearray(), bytearray()
    for words in struct.iter_unpack(f"<{width}H", data):
        peak = max(word & 0x7fff for word in words)
        if peak >= 0x7f80:
            raise ValueError("non-finite BF16 weight")
        scales.extend(struct.pack("<f", _bf16_magnitudes()[peak] / 127))
        if peak:
            codes.extend(map(_int8_codes(peak).__getitem__, words))
        else:
            codes.extend(bytes(width))
    return codes, scales


def reconstructed(matrix, group, fp8, bf16_scale=False):
    """F32 reconstruction, rounding the code to nearest even before storing its F32 scale."""
    import torch
    n, k = matrix.shape
    width = group or k
    if matrix.dtype != torch.bfloat16 or k % width:
        raise ValueError(f"expected a divisible BF16 matrix, got {matrix.shape}, group {group}")
    result = torch.empty((n, k), dtype=torch.float32)
    limit = 448 if fp8 else 127
    for src, dst in zip(matrix.split(128), result.split(128)):
        blocks = src.double().reshape(-1, width)
        peak = blocks.abs().amax(1, keepdim=True)
        if not torch.isfinite(peak).all():
            raise ValueError("non-finite BF16 weight")
        scale = (peak / limit).float()
        if bf16_scale:
            scale = scale.bfloat16().float()
            normalized = (blocks / scale.masked_fill(scale == 0, 1)).clamp(-limit, limit)
        else:
            normalized = (blocks * limit) / peak.masked_fill(peak == 0, 1)
        codes = normalized.to(torch.float8_e4m3fn) if fp8 else normalized.round().to(torch.int8)
        dst.copy_((codes.float() * scale).reshape_as(dst))
    return result


def replay(weights, target, fx, *, backbone):
    """Only the selected matmuls use F32 dequantized weights and BF16 epilogues."""
    import torch
    import dfly2_ref as ref
    from torch.overrides import TorchFunctionMode

    class QuantizedMatmul(TorchFunctionMode):
        # The Track A oracle has two BF16 weight operations: dense linear and
        # grouped wo_a. Only substituted weights have mixed operand dtypes.
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.nn.functional.linear:
                x, weight = args
                if x.dtype == torch.bfloat16 and weight.dtype == torch.float32:
                    return func(x.float(), weight).to(x.dtype)
            if func is torch.einsum and args[0] == "...gd,grd->...gr":
                equation, x, weight = args
                if x.dtype == torch.bfloat16 and weight.dtype == torch.float32:
                    return func(equation, x.float(), weight).to(x.dtype)
            return func(*args, **(kwargs or {}))

    with QuantizedMatmul():
        if backbone:
            inputs = (fx[k] for k in ("anchor_ids", "anchor_pos", "prev_hidden", "rings", "plane", "indices"))
            return ref.draft_round(weights, target, *inputs, logits=True)
        return ref.correction_round(weights, target, *ref.replay_inputs(weights, target, fx), logits=True)


def sweep(model, target_dir, fixture_root, bf16_scales=False):
    import torch
    from dfly2_ref import Weights
    from dump_fixtures import E2E_CASES, load_fixture, target_weights

    weights = Weights.draft(model)
    target = target_weights(target_dir)
    cases = []
    for b, length in E2E_CASES:
        fx = load_fixture(fixture_root / f"B{b}_L{length}")
        gold = replay(weights, target, fx, backbone=True)
        for name in ("final_norm", "draft_tokens"):
            if not torch.equal(gold[name], fx[name]):
                raise ValueError(f"BF16 oracle differs from stored {name} for B{b}_L{length}")
        cases.append((fx, gold["logits"].double()))

    for fp8, group in ((False, 0), (False, 128), (False, 32), (True, 32)):
        if bf16_scales and (not group or fp8):
            continue
        changed = {}
        for scope, keys in (("hc_only", HC_KEYS), ("hc_plus_backbone", BACKBONE_KEYS)):
            changed.update((key, reconstructed(weights[key], group, fp8, bf16_scales)) for key in keys)
            matched = total = 0
            worst_cos = 1.
            max_abs = 0.
            for fx, gold in cases:
                result = replay(ChainMap(changed, weights), target, fx, backbone=scope == "hc_plus_backbone")
                actual = result["logits"].double()
                matched += int((result["draft_tokens"] == fx["draft_tokens"]).sum())
                total += fx["draft_tokens"].numel()
                worst_cos = min(worst_cos, float(torch.nn.functional.cosine_similarity(gold, actual, dim=-1).min()))
                max_abs = max(max_abs, float((actual - gold).abs().max()))
            print(json.dumps(dict(format="e4m3" if fp8 else "int8", scale="bf16" if bf16_scales else "f32",
                                  group=group, scope=scope,
                                  matched=matched, total=total, worst_cos=worst_cos, max_abs=max_abs)), flush=True)


if __name__ == "__main__":
    import torch
    from dump_fixtures import SCRATCH, TARGET
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--target", type=Path, default=TARGET)
    parser.add_argument("--fixtures", type=Path, default=SCRATCH / "fixtures" / "dfly2_e2e_fixture")
    parser.add_argument("--bf16-scales", action="store_true", help="investigate rounded scales (grouped INT8 only)")
    args = parser.parse_args()
    torch.set_num_threads(6)
    with torch.inference_mode():
        sweep(args.model, args.target, args.fixtures, args.bf16_scales)
