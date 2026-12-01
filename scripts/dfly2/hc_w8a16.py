"""Measure serial draft agreement with F32-scaled INT8 and E4M3 dense weights."""
import argparse
import csv
import json
import struct
from bisect import bisect_left, bisect_right
from collections import ChainMap
from functools import lru_cache
from pathlib import Path

from hc_mxfp4 import HC, _bf16_magnitudes, weight_key
from inspect_checkpoint import DEFAULT_MODEL

EH_PROJ = "model.mtp_fusion.eh_proj.weight"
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


class TeacherEmbeddings:
    """Look up the anchor and only the BF16 predecessors reached at this step."""

    def __init__(self, embedding, tokens):
        self.embedding = embedding
        self.tokens = tokens
        self.step = 0

    def __getitem__(self, previous):
        if previous.shape != (self.tokens.shape[0], self.tokens.shape[1] + 1) or self.step >= self.tokens.shape[1]:
            raise ValueError("unexpected correction embedding lookup")
        ids = previous[:, :1].expand_as(previous).clone()
        # Slot 0 and the predecessor for step 0 both contain the anchor.
        ids[:, 2:2+self.step] = self.tokens[:, :self.step]
        self.step += 1
        return self.embedding[ids]


def replay(weights, target, fx, *, backbone, paired=False):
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
            probes, cs, ctx = ref.backbone_round(weights, target, *inputs)
            args = fx["anchor_ids"], probes["final_norm"], cs, ctx
        else:
            args = ref.replay_inputs(weights, target, fx)
        result = ref.correction_round(weights, target, *args, logits=True)
        if backbone:
            result.update(probes)
        if paired:
            teacher = TeacherEmbeddings(target["embed.weight"], fx["draft_tokens"])
            forced_target = {"embed.weight": teacher, "head.weight": target["head.weight"]}
            forced = ref.correction_round(weights, forced_target, *args, logits=True)
            if teacher.step != fx["draft_tokens"].size(1):
                raise ValueError("incomplete teacher-forced replay")
            result["teacher_logits"] = forced["logits"]
        return result


FLIP_FIELDS = ("mode", "case", "stream", "step", "history", "same_prefix", "bf16_id", "candidate_id",
               "bf16_top2_margin", "candidate_top2_margin", "bf16_pair_margin", "candidate_pair_margin")


def paired_decisions(writer, mode, case, gold, reference_ids, result):
    import torch
    ar = result["draft_tokens"]
    forced_logits = result["teacher_logits"]
    forced = forced_logits.argmax(-1)
    prefix = torch.ones_like(ar, dtype=torch.bool)
    prefix[:, 1:] = (ar == reference_ids)[:, :-1].long().cumprod(1).bool()
    if not torch.equal(result["logits"][prefix], forced_logits[prefix]):
        raise ValueError(f"{mode} {case}: different logits for identical histories")
    for history, ids, logits in (("autoregressive", ar, result["logits"]),
                                 ("teacher_forced", forced, forced_logits)):
        for stream, step in (ids != reference_ids).nonzero().tolist():
            a, b = int(reference_ids[stream, step]), int(ids[stream, step])
            ref, cand = gold[stream, step].double(), logits[stream, step].double()
            ref_top = ref.topk(2).values
            cand_top = cand.topk(2).values
            writer.writerow(dict(mode=mode, case=case, stream=stream, step=step, history=history,
                                 same_prefix=history == "teacher_forced" or bool(prefix[stream, step]),
                                 bf16_id=a, candidate_id=b,
                                 bf16_top2_margin=float(ref_top[0] - ref_top[1]),
                                 candidate_top2_margin=float(cand_top[0] - cand_top[1]),
                                 bf16_pair_margin=float(ref[a] - ref[b]),
                                 candidate_pair_margin=float(cand[b] - cand[a])))
    return int((forced == reference_ids).sum())


def sweep(model, target_dir, fixture_root, bf16_scales=False, flip_file=None):
    import torch
    from dfly2_ref import Weights
    from dump_fixtures import E2E_CASES, load_fixture, target_weights

    weights = Weights.draft(model)
    target = target_weights(target_dir)
    writer = None
    if flip_file is not None:
        writer = csv.DictWriter(flip_file, FLIP_FIELDS, delimiter="\t")
        writer.writeheader()
    cases = []
    for b, length in E2E_CASES:
        fx = load_fixture(fixture_root / f"B{b}_L{length}")
        gold = replay(weights, target, fx, backbone=True, paired=writer is not None)
        if writer is not None and not torch.equal(gold["teacher_logits"], gold["logits"]):
            raise ValueError(f"BF16 teacher-forced logits differ for B{b}_L{length}")
        for name in ("final_norm", "draft_tokens"):
            if not torch.equal(gold[name], fx[name]):
                raise ValueError(f"BF16 oracle differs from stored {name} for B{b}_L{length}")
        cases.append((f"B{b}_L{length}", fx, gold["logits"].double()))

    for fp8, group in ((False, 0), (False, 128), (False, 32), (True, 32)):
        if bf16_scales and (not group or fp8):
            continue
        changed = {}
        for scope, keys in (("hc_only", HC_KEYS), ("hc_plus_backbone", BACKBONE_KEYS)):
            changed.update((key, reconstructed(weights[key], group, fp8, bf16_scales)) for key in keys)
            matched = teacher_matched = total = 0
            worst_cos = 1.
            max_abs = 0.
            mode = ("hc" if scope == "hc_only" else "all") + ("_g" + str(group) if group else "_row")
            if fp8:
                mode += "_e4m3"
            for case, fx, gold in cases:
                result = replay(ChainMap(changed, weights), target, fx, backbone=scope == "hc_plus_backbone",
                                paired=writer is not None)
                if writer is not None:
                    teacher_matched += paired_decisions(writer, mode, case, gold, fx["draft_tokens"], result)
                actual = result["logits"].double()
                matched += int((result["draft_tokens"] == fx["draft_tokens"]).sum())
                total += fx["draft_tokens"].numel()
                worst_cos = min(worst_cos, float(torch.nn.functional.cosine_similarity(gold, actual, dim=-1).min()))
                max_abs = max(max_abs, float((actual - gold).abs().max()))
            print(json.dumps(dict(format="e4m3" if fp8 else "int8", scale="bf16" if bf16_scales else "f32",
                                  group=group, scope=scope,
                                  matched=matched, total=total, worst_cos=worst_cos, max_abs=max_abs,
                                  **(dict(mode=mode, teacher_matched=teacher_matched) if writer else {}))), flush=True)
            if flip_file is not None:
                flip_file.flush()


def fusion_replay(model, target_dir, fixture_root):
    """Compare the G128 fusion-only candidate with the full BF16 serial draft."""
    import torch
    from dfly2_ref import Weights
    from dump_fixtures import E2E_CASES, load_fixture, target_weights
    weights = Weights.draft(model)
    target = target_weights(target_dir)
    candidate = ChainMap({EH_PROJ: reconstructed(weights[EH_PROJ], 128, False)}, weights)
    for batch, length in E2E_CASES:
        case = f"B{batch}_L{length}"
        fx = load_fixture(fixture_root / case)
        gold = replay(weights, target, fx, backbone=True)
        if not torch.equal(gold["draft_tokens"], fx["draft_tokens"]):
            raise ValueError(f"BF16 oracle differs from {case}")
        actual = replay(candidate, target, fx, backbone=True)
        a, b = gold["logits"].float(), actual["logits"].float()
        yield dict(case=case, matched=int((actual["draft_tokens"] == fx["draft_tokens"]).sum()),
                   total=fx["draft_tokens"].numel(), max_abs=(a-b).abs().max().item(),
                   worst_cos=torch.nn.functional.cosine_similarity(a, b, dim=-1).min().item())


if __name__ == "__main__":
    import torch
    from dump_fixtures import SCRATCH, TARGET
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--target", type=Path, default=TARGET)
    parser.add_argument("--fixtures", type=Path, default=SCRATCH / "fixtures" / "dfly2_e2e_fixture")
    parser.add_argument("--bf16-scales", action="store_true", help="investigate rounded scales (grouped INT8 only)")
    parser.add_argument("--quant-eh-proj", action="store_true", help="replay only the W8A16 G128 fusion change")
    parser.add_argument("--flip-report", type=Path, help="compare both histories and write every flipped decision as TSV")
    args = parser.parse_args()
    torch.set_num_threads(6)
    with torch.inference_mode():
        if args.quant_eh_proj:
            if args.flip_report or args.bf16_scales:
                parser.error("--quant-eh-proj uses G128/F32 and its own per-fixture report")
            for row in fusion_replay(args.model, args.target, args.fixtures):
                print(json.dumps(row), flush=True)
        elif args.flip_report:
            with args.flip_report.open("x", newline="") as f:
                sweep(args.model, args.target, args.fixtures, args.bf16_scales, f)
        else:
            sweep(args.model, args.target, args.fixtures, args.bf16_scales)
