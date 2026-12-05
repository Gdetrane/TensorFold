"""Fit the Markov table, final hidden residual, or both with the three EXL3 stages frozen.

Use --mode joint --rank 128 --markov-rank 8 --frozen-head HEAD for a joint fit.
Markov-only v1 replay retains its original --stock/--train/--val/--out interface.
Set TF_DS_TRITON_PDL=0 for CUDA Markov scoring on pre-Blackwell devices.
"""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from extract_head_fp16 import read_head
from markov import Correction, math_setup, rollout, scores, stock, tensor_digest


def loss(logits, labels, top, values, lse, ce_weight):
    """KL over teacher top-k singleton bins plus one tail bin, and full-vocabulary CE."""
    teacher_lp = values.double() - lse.double().unsqueeze(-1)
    p = teacher_lp.exp()
    rest = (1 - p.sum(-1)).clamp_min(0)
    z = logits.logsumexp(-1)
    logq = logits.gather(-1, top) - z.unsqueeze(-1)
    other = logits.scatter(-1, top, -torch.inf).logsumexp(-1) - z
    kl = (p * (teacher_lp - logq)).sum(-1) + torch.special.xlogy(rest, rest) - rest * other
    ce = F.cross_entropy(logits.flatten(0, -2), labels.flatten())
    return ce_weight * ce + (1 - ce_weight) * kl.mean().float()


SCHEMAS = ("dspark-t2-replay-v1", "dspark-t2-replay-v2")
INTEGERS = (torch.int32, torch.int64)


def dataset(path, head_sha, embed_sha):
    m = json.loads((path / "manifest.json").read_text())
    if (m["schema"] not in SCHEMAS or m["head_sha256"] != head_sha
            or m["embed_sha256"] != embed_sha or m["depth"] != 2 or not m["frames"]):
        raise ValueError(f"{path}: incompatible replay")
    if m["schema"] == SCHEMAS[1] and m.get("source") == "spark-tp2":
        # Captured directly from both ranks. These manifests carry the serving
        # digests and complete loop/CD configuration in place of a replay error.
        keys = ("loop_digest", "tfq3_digest", "scale", "cd_ref", "cd_space", "cd_omega", "cd_margin")
    else:
        if not 0 <= m.get("score_max_abs", math.inf) < 1e-3:
            raise ValueError(f"{path}: unverified replay")
        keys = ("adapter_sha256", "scale")
    m["teacher"] = {k: m[k] for k in keys}
    return m


def valid_mask(value):
    t = torch.as_tensor(value)
    if t.dtype not in (*INTEGERS, torch.bool, torch.uint8, torch.int8, torch.int16):
        raise ValueError("invalid valid_slots type")
    if t.numel() == 1 and t.dtype != torch.bool and 1 <= int(t.item()) <= 5:
        return torch.arange(5) < int(t.item())
    if t.shape != (5,) or not ((t == 0) | (t == 1)).all() or not t.any():
        raise ValueError("invalid valid_slots mask")
    return t.bool()


@dataclass
class Batch:
    base: torch.Tensor | None
    captured: torch.Tensor
    hidden: torch.Tensor | None
    mask: torch.Tensor
    tokens: torch.Tensor
    ids: torch.Tensor
    values: torch.Tensor
    lse: torch.Tensor
    greedy: torch.Tensor


def frame(path, row, schema, vocab, width):
    t = load_file(path / row["file"])
    v2 = schema == SCHEMAS[1]
    if v2:
        mask = valid_mask(t.get("valid_slots", row.get("valid_slots", [])))
        if "valid_slots" in row and not torch.equal(mask, valid_mask(row["valid_slots"])):
            raise ValueError("inconsistent valid_slots")
    else:
        mask = torch.ones(5, dtype=torch.bool)
    base, h = t.get("base"), t.get("h_draft_final")
    if v2 and (h is None or h.dtype != torch.bfloat16 or h.ndim != 2 or h.shape[0] != 5
               or h.shape[1] != (width or 5120)):
        raise ValueError("expected BF16 h_draft_final [5,hidden]")
    if base is None and (not v2 or width is None):
        raise ValueError("replay without base needs --frozen-head")
    if base is not None and (base.shape != (5, vocab) or base.dtype != torch.float32):
        raise ValueError("invalid captured base")
    tokens, ids, values, lse, greedy = (t[k] for k in ("tokens", "top_ids", "top_logits", "logsumexp", "teacher_argmax"))
    if (tokens.shape != (6,) or ids.ndim != 2 or ids.size(0) != 5 or not 1 <= ids.size(1) < vocab
            or ids.shape != values.shape or greedy.shape != (5,) or lse.shape != (5,)
            or any(x.dtype not in INTEGERS for x in (tokens, ids, greedy))
            or not all(x.is_floating_point() for x in (values, lse))):
        raise ValueError("invalid calibration frame layout")
    # Padding is outside supervision. It may contain sentinels, including NaNs.
    need = F.pad(mask, (0, 1)) | F.pad(mask, (1, 0))
    if (any(x.min() < 0 or x.max() >= vocab for x in (tokens[need], ids[mask], greedy[mask]))
            or not all(x[mask].isfinite().all() for x in (values, lse, h, base) if x is not None)
            or (ids[mask].sort().values.diff() == 0).any()
            or (values[mask].double().logsumexp(-1) - lse[mask].double()).max() > 2e-5):
        raise ValueError("invalid calibration frame values")
    return Batch(None if base is None else base.masked_fill(~mask[:, None], 0), torch.tensor(base is not None),
                 None if h is None else h.masked_fill(~mask[:, None], 0), mask,
                 tokens.masked_fill(~need, 0).long(), ids.long(), values, lse, greedy)


def batches(path, manifest, rows, size, device, vocab, width):
    for at in range(0, len(rows), size):
        files = [frame(path, r, manifest["schema"], vocab, width) for r in rows[at:at + size]]
        cols = {}
        for name in Batch.__dataclass_fields__:
            parts = [getattr(f, name) for f in files]
            example = next((p for p in parts if p is not None), None)
            if example is None:
                cols[name] = None
            else:
                cols[name] = torch.stack([p if p is not None else torch.zeros_like(example) for p in parts]).to(device)
        yield Batch(**cols)


class FrozenProjection(torch.autograd.Function):
    """Keep only the FP16 head. Widen one vocabulary tile for each FP32 forward/backward dot."""
    @staticmethod
    def forward(ctx, x, head, chunk):
        ctx.save_for_backward(head)
        ctx.chunk = chunk
        result = x.new_empty((*x.shape[:-1], len(head)))
        for start in range(0, len(head), chunk):
            tile = head[start:start + chunk].to(x.device, torch.float32)
            result[..., start:start + len(tile)] = F.linear(x, tile)
        return result

    @staticmethod
    def backward(ctx, grad):
        head, = ctx.saved_tensors
        dx = grad.new_zeros((*grad.shape[:-1], head.shape[1]))
        for start in range(0, len(head), ctx.chunk):
            tile = head[start:start + ctx.chunk].to(grad.device, torch.float32)
            dx += grad[..., start:start + len(tile)] @ tile
        return dx, None, None


class Residual(torch.nn.Module):
    def __init__(self, width, rank, device):
        super().__init__()
        if not 64 <= rank <= 256:
            raise ValueError("hidden adapter rank must be 64..256")
        self.down = torch.nn.Parameter(torch.randn(rank, width, device=device) / math.sqrt(width))
        self.up = torch.nn.Parameter(torch.zeros(width, rank, device=device))

    def forward(self, h):
        # Exercise the native FP16 weight and final BF16 rounding on every update.
        z = F.silu(F.linear(h.float(), self.down.half().float()))
        return (h.float() + F.linear(z, self.up.half().float())).bfloat16().float()


def base_logits(batch, adapter, frozen, chunk):
    if adapter is None and batch.captured.all():
        return batch.base
    h = batch.hidden.float()
    adapted = h if adapter is None else adapter(h)
    # Anchor captured rows at their exact EXL3 scores. Only the residual uses
    # the dense dequantization. Rows without a capture use the complete projection.
    x = torch.where(batch.captured[:, None, None], adapted - h, adapted)
    predicted = FrozenProjection.apply(x, frozen, chunk)
    return predicted if batch.base is None else batch.base + predicted


def objective(logits, batch, ce_weight):
    m = batch.mask
    return loss(logits[m], batch.tokens[:, 1:][m], batch.ids[m], batch.values[m], batch.lse[m], ce_weight)


@torch.no_grad()
def evaluate(data, head, embedding, adapter, frozen, chunk, ce_weight):
    count = kept = teacher_first = first_count = valid = 0
    total_loss = 0.
    hits = torch.zeros(5, dtype=torch.int64)
    slots = torch.zeros_like(hits)
    for batch in data:
        base = base_logits(batch, adapter, frozen, chunk)
        m = batch.mask
        if (m[:, 1:] & ~m[:, :-1]).any():
            # A disjoint supervised span starts from its recorded predecessor.
            previous = batch.tokens[:, 0]
            picks = []
            for slot, row in enumerate(base.unbind(1)):
                if slot:
                    previous = torch.where(m[:, slot - 1], previous, batch.tokens[:, slot])
                previous = scores(row, previous, head, embedding).argmax(-1)
                picks.append(previous)
            predicted = torch.stack(picks, dim=1)
        else:
            predicted = rollout(base, batch.tokens, head, embedding)
        teacher_first += ((predicted[:, 0] == batch.greedy[:, 0]) & m[:, 0]).sum().item()
        first_count += m[:, 0].sum().item()
        match = (predicted == batch.tokens[:, 1:]) & m
        kept += match.cumprod(-1).sum().item()
        hits += match.sum(0).cpu()
        slots += m.sum(0).cpu()
        logits = scores(base, batch.tokens[:, :-1], head, embedding)
        n = m.sum().item()
        total_loss += n * objective(logits, batch, ce_weight).item()
        valid += n
        count += len(m)
    return {"blocks": count, "valid_slots": valid, "mean_matching_prefix": kept / count,
            "slot_accuracy": [h / n if n else None for h, n in zip(hits.tolist(), slots.tolist())],
            "loss": total_loss / valid, "first_slot_teacher_greedy": teacher_first / first_count if first_count else None}


def fit(args, head, embedding, frozen=None):
    math_setup()
    mode = getattr(args, "mode", "markov")
    chunk = getattr(args, "vocab_chunk", 2048)
    if (min(args.epochs, args.batch_size, chunk) < 1 or not 0 <= args.ce_weight <= 1
            or not math.isfinite(args.lr) or args.lr <= 0):
        raise ValueError("invalid training hyperparameters")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    head_sha, embed_sha = tensor_digest(head), tensor_digest(embedding)
    train = dataset(args.train, head_sha, embed_sha)
    val = dataset(args.val, head_sha, embed_sha)
    if train["teacher"] != val["teacher"]:
        raise ValueError("training and validation used different T=2 teachers")
    for key in ("group", "row", "task"):
        left = {r[key] for r in train["frames"] if r.get(key) is not None}
        if any(r.get(key) in left for r in val["frames"]):
            raise ValueError(f"training and validation overlap by {key}")
    if mode != "markov" and (frozen is None or any(m["schema"] != SCHEMAS[1] for m in (train, val))):
        raise ValueError("hidden adapter training requires v2 frames and --frozen-head")
    width = None
    frozen_sha = None
    if frozen is not None:
        if frozen.ndim != 2 or len(frozen) != len(head) or frozen.dtype != torch.float16:
            raise ValueError("invalid frozen vocabulary head")
        width = frozen.size(1)
        frozen_sha = tensor_digest(frozen)
        if any(m.get("shared_head_sha256", frozen_sha) != frozen_sha for m in (train, val)):
            raise ValueError("shared head SHA-256 mismatch")
        if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] > frozen.nbytes + (2 << 30):
            frozen = frozen.to(device)
    h, e = head.to(device), embedding.to(device)
    markov = None if mode == "adapter" else Correction(h, args.rank if mode == "markov" else args.markov_rank)
    adapter = None if mode == "markov" else Residual(width, args.rank, device)
    params = [p for model in (markov, adapter) if model is not None for p in model.parameters()]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)

    def measured(w, residual):
        data = batches(args.val, val, val["frames"], args.batch_size, device, len(h), width)
        return evaluate(data, w, e, residual, frozen, chunk, args.ce_weight)

    baseline = measured(h, None)
    print(json.dumps({"epoch": 0, **baseline}), flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    best = None
    for epoch in range(1, args.epochs + 1):
        order = list(train["frames"])
        rng.shuffle(order)
        for batch in batches(args.train, train, order, args.batch_size, device, len(h), width):
            optimizer.zero_grad(set_to_none=True)
            base = base_logits(batch, adapter, frozen, chunk)
            w = h if markov is None else markov.merged()
            logits = scores(base, batch.tokens[:, :-1], w, e)
            cost = objective(logits, batch, args.ce_weight)
            if not torch.isfinite(cost):
                raise ValueError("nonfinite training loss")
            cost.backward()
            optimizer.step()
            del cost, w, logits, base
        with torch.no_grad():
            candidate = h if markov is None else markov.merged()
            metrics = measured(candidate, adapter)
            if not math.isfinite(metrics["loss"]):
                raise ValueError("nonfinite validation loss")
            print(json.dumps({"epoch": epoch, **metrics}), flush=True)
            key = metrics["mean_matching_prefix"], -metrics["loss"]
            if best is None or key > best:
                best = key
                tensors = {}
                meta = {"format": "dspark-t2-fit-v1" if adapter is None else "dspark-t2-fit-v2",
                        "mode": mode, "stock_sha256": head_sha, "embed_sha256": embed_sha,
                        "teacher": json.dumps(train["teacher"], sort_keys=True), "epoch": str(epoch),
                        "baseline": json.dumps(baseline), "candidate": json.dumps(metrics)}
                if "adapter_sha256" in train:
                    meta["teacher_sha256"] = train["adapter_sha256"]
                if markov is not None:
                    tensors["merged"] = candidate.cpu()
                    meta["payload_sha256"] = tensor_digest(tensors["merged"])
                if adapter is not None:
                    meta["shared_head_sha256"] = frozen_sha
                    for name in ("down", "up"):
                        tensors[name] = getattr(adapter, name).half().cpu()
                        meta[name + "_sha256"] = tensor_digest(tensors[name])
                if not all(t.isfinite().all() for t in tensors.values()):
                    raise ValueError("nonfinite fitted weight")
                tmp = args.out / "best.tmp"
                save_file(tensors, tmp, metadata=meta)
                tmp.replace(args.out / "best.safetensors")
            del candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "train", "val", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--engine", type=Path, help="frozen Python TensorFold checkout for CUDA scoring")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4, help="five-token blocks per update")
    parser.add_argument("--mode", choices=("markov", "adapter", "joint"), default="markov")
    parser.add_argument("--rank", type=int, help="Markov rank (default 8) or hidden adapter rank (default 128)")
    parser.add_argument("--markov-rank", type=int, choices=(8, 32, 64, 256), default=8, help="joint mode")
    parser.add_argument("--frozen-head", type=Path, help="extract_head_fp16.py cache")
    parser.add_argument("--vocab-chunk", type=int, default=2048, help="FP32 frozen head projection tile size")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--ce-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.rank is None:
        args.rank = 8 if args.mode == "markov" else 128
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("stock-table training requires CUDA for inference-score parity")
    torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    if args.engine:
        sys.path.insert(0, str(args.engine / "src"))
    fit(args, *stock(args.stock), read_head(args.frozen_head) if args.frozen_head else None)
    print(json.dumps({"cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                      "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}))


if __name__ == "__main__":
    main()
