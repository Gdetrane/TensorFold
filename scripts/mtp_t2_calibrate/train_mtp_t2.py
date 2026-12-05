"""Fit a feature-space correction with all three EXL3 DSpark stages frozen."""
import argparse
import json
import math
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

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


def dataset(path, head_sha, embed_sha):
    m = json.loads((path / "manifest.json").read_text())
    if (m["schema"] != "dspark-t2-replay-v1" or m["head_sha256"] != head_sha
            or m["embed_sha256"] != embed_sha or m["depth"] != 2 or not m["frames"]
            or not 0 <= m["score_max_abs"] < 1e-3):
        raise ValueError(f"{path}: incompatible or unverified replay")
    return m


def batches(path, rows, size, device, vocab):
    for at in range(0, len(rows), size):
        files = [load_file(path / r["file"]) for r in rows[at:at + size]]
        base, tokens, ids, values, lse, greedy = (torch.stack([t[k] for t in files]) for k in
                                          ("base", "tokens", "top_ids", "top_logits", "logsumexp", "teacher_argmax"))
        if (base.shape[1:] != (5, vocab) or tokens.shape[1:] != (6,) or ids.ndim != 3
                or ids.shape[1] != 5 or not 1 <= ids.size(-1) < vocab or ids.shape != values.shape
                or greedy.shape != base.shape[:-1] or lse.shape != base.shape[:-1] or base.dtype != torch.float32
                or not all(a.dtype in (torch.int32, torch.int64) for a in (tokens, ids, greedy))
                or not all(torch.isfinite(a).all() for a in (base, values, lse))
                or any(a.min() < 0 or a.max() >= vocab for a in (tokens, ids, greedy))
                or (ids.sort().values.diff() == 0).any()
                or (values.double().logsumexp(-1) - lse.double()).max() > 2e-5):
            raise ValueError("invalid calibration frame")
        yield (base.to(device), tokens.long().to(device), ids.long().to(device),
               values.to(device), lse.to(device), greedy.to(device))


@torch.no_grad()
def evaluate(path, rows, size, head, embedding, ce_weight):
    count = 0
    kept = 0
    teacher_first = 0
    total_loss = 0.
    slot_hits = [0] * 5
    for base, tokens, top, values, lse, greedy in batches(path, rows, size, head.device, head.size(0)):
        predicted = rollout(base, tokens, head, embedding)
        teacher_first += (predicted[:, 0] == greedy[:, 0]).sum().item()
        match = predicted == tokens[:, 1:]
        kept += match.cumprod(-1).sum().item()
        slot_hits = [a + b for a, b in zip(slot_hits, match.sum(0).tolist())]
        logits = scores(base, tokens[:, :-1], head, embedding)
        total_loss += len(tokens) * loss(logits, tokens[:, 1:], top, values, lse, ce_weight).item()
        count += len(tokens)
    return {"blocks": count, "mean_matching_prefix": kept / count,
            "slot_accuracy": [n / count for n in slot_hits], "loss": total_loss / count,
            "first_slot_teacher_greedy": teacher_first / count}


def fit(args, head, embedding):
    math_setup()
    if (min(args.epochs, args.batch_size) < 1 or not 0 <= args.ce_weight <= 1
            or not math.isfinite(args.lr) or args.lr <= 0):
        raise ValueError("invalid training hyperparameters")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    head_sha, embed_sha = tensor_digest(head), tensor_digest(embedding)
    train = dataset(args.train, head_sha, embed_sha)
    val = dataset(args.val, head_sha, embed_sha)
    if (train["adapter_sha256"], train["scale"]) != (val["adapter_sha256"], val["scale"]):
        raise ValueError("training and validation used different T=2 teachers")
    for key in ("group", "row", "task"):
        left = {r[key] for r in train["frames"] if r.get(key)}
        if any(r.get(key) in left for r in val["frames"]):
            raise ValueError(f"training and validation overlap by {key}")
    h, e = head.to(device), embedding.to(device)
    model = Correction(h, args.rank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
    def measured(w):
        return evaluate(args.val, val["frames"], args.batch_size, w, e, args.ce_weight)
    baseline = measured(h)
    print(json.dumps({"epoch": 0, **baseline}), flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    best = None
    for epoch in range(1, args.epochs + 1):
        order = list(train["frames"])
        rng.shuffle(order)
        for base, tokens, top, values, lse, _ in batches(args.train, order, args.batch_size, device, len(h)):
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model(base, tokens, e), tokens[:, 1:], top, values, lse, args.ce_weight)
            if not torch.isfinite(objective):
                raise ValueError("nonfinite training loss")
            objective.backward()
            optimizer.step()
        with torch.no_grad():
            candidate = model.merged()
            if not candidate.isfinite().all():
                raise ValueError("nonfinite merged weights")
            metrics = measured(candidate)
            print(json.dumps({"epoch": epoch, **metrics}), flush=True)
            key = metrics["mean_matching_prefix"], -metrics["loss"]
            if best is None or key > best:
                best = key
                payload = candidate.cpu()
                meta = {"format": "dspark-t2-fit-v1", "payload_sha256": tensor_digest(payload),
                        "stock_sha256": head_sha, "embed_sha256": embed_sha,
                        "teacher_sha256": train["adapter_sha256"], "epoch": str(epoch),
                        "baseline": json.dumps(baseline), "candidate": json.dumps(metrics)}
                tmp = args.out / "best.tmp"
                save_file({"merged": payload}, tmp, metadata=meta)
                tmp.replace(args.out / "best.safetensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "train", "val", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--engine", type=Path, help="frozen Python TensorFold checkout for CUDA scoring")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4, help="five-token blocks per update")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--ce-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda", help="CUDA device for the TensorFold inference dot")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("stock-table training requires CUDA for inference-score parity")
    if device.index is not None:
        torch.cuda.set_device(device)
    if args.engine:
        sys.path.insert(0, str(args.engine / "src"))
    fit(args, *stock(args.stock))


if __name__ == "__main__":
    main()
