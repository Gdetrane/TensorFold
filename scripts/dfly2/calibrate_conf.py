"""Record reached proposal decisions and fit conditional Platt probabilities."""
import argparse
import json
import math
import struct
from collections import Counter
from pathlib import Path

# The FP32 endpoints applied by choose_token before probabilities reach dr.confs.
P_MIN, P_MAX = struct.unpack("<2f", struct.pack("<2f", 1e-6, 1 - 1e-6))


def logit(p):
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError(f"invalid p_1: {p}")
    p = min(P_MAX, max(P_MIN, p))
    return math.log(p) - math.log1p(-p)


def sigmoid(z):
    e = math.exp(-abs(z))
    return 1 / (1 + e) if z >= 0 else e / (1 + e)


def nll(points, a, b):
    total = 0.
    for x, y in points:
        z = a * x + b
        total += max(0., -z if y else z) + math.log1p(math.exp(-abs(z)))
    return total / len(points)


def fit(points):
    """Two-variable Newton solve for the unpenalized binary NLL."""
    if not points:
        raise ValueError("empty training set")
    pos = [x for x, y in points if y == 1]
    neg = [x for x, y in points if y == 0]
    if not pos or not neg:
        raise ValueError("fitting needs both accepted and rejected steps")
    if min(pos) >= max(neg) or min(neg) >= max(pos):
        raise ValueError("constant or separable logits: no unique finite Platt fit")
    a, b = 0., math.log(len(pos) / len(neg))
    for _ in range(100):
        ga = gb = aa = ab = bb = 0.
        for x, y in points:
            p = sigmoid(a * x + b)
            d = p * (1 - p)
            ga += (p - y) * x
            gb += p - y
            aa += d * x * x
            ab += d * x
            bb += d
        if max(abs(ga), abs(gb)) / len(points) < 1e-10:
            return a, b
        det = aa * bb - ab * ab
        if det <= 0:
            raise ValueError("singular Platt fit")
        da, db = (bb * ga - ab * gb) / det, (aa * gb - ab * ga) / det
        loss = nll(points, a, b)
        step = 1.
        while step > 1e-10 and nll(points, a - step * da, b - step * db) > loss:
            step *= .5
        a, b = a - step * da, b - step * db
    raise ValueError("Platt fit did not converge")


def reliability(points, a, b):
    bins = [[0, 0., 0] for _ in range(10)]
    for x, y in points:
        p = sigmoid(a * x + b)
        bucket = bins[min(9, int(p * 10))]
        bucket[0] += 1
        bucket[1] += p
        bucket[2] += y
    table = [{"bin": i, "count": n, "mean_p": s / n, "accepted_rate": y / n}
             for i, (n, s, y) in enumerate(bins) if n]
    return {"ece": sum(abs(s - y) for n, s, y in bins) / len(points),
            "nll": nll(points, a, b), "bins": table}


def load_pairs(path):
    points, prompts, steps = [], set(), Counter()
    with path.open() as src:
        for line in src:
            row = json.loads(line)
            y, k, prompt = row["accepted"], row["k"], row["prompt_id"]
            if (y not in (0, 1) or type(k) is not int or not 0 <= k < 5 or
                    not isinstance(prompt, str) or not prompt):
                raise ValueError(f"invalid calibration row in {path}")
            points.append((logit(row["p_1"]), y))
            prompts.add(prompt)
            steps[k] += 1
    if not points:
        raise ValueError(f"empty calibration dataset: {path}")
    return points, prompts, {k: steps[k] for k in range(5)}


def fit_report(training, evaluation):
    train, train_prompts, train_steps = load_pairs(training)
    test, test_prompts, test_steps = load_pairs(evaluation)
    if train_prompts & test_prompts:
        raise ValueError("training and evaluation must use disjoint prompts")
    a, b = fit(train)
    return {"TF_DS_DFLY2_CONF_A": a, "TF_DS_DFLY2_CONF_B": b, "train_steps": train_steps,
            "eval_steps": test_steps, "before": reliability(test, 1., 0.), "after": reliability(test, a, b)}


def decisions(probes, target, prompts):
    from dfly2_ref import accepted_prefix
    scores = probes["logits"].float()
    tokens = probes["draft_tokens"]
    lengths = accepted_prefix(tokens, target, scores.size(-1))
    shifted = scores.double() - scores.amax(-1, keepdim=True)
    p = (-shifted.logsumexp(-1)).exp().float()
    if len(prompts) != len(tokens) or any(not isinstance(i, str) or not i for i in prompts):
        raise ValueError("expected one stable prompt_id per stream")
    for stream, accepted in enumerate(lengths.tolist()):
        for k in range(min(5, accepted + 1)):
            yield {"prompt_id": prompts[stream], "k": k, "p_1": p[stream, k].item(), "accepted": int(k < accepted)}


def record(paths, model, target_dir, matrices):
    from collections import ChainMap

    import torch
    from dfly2_ref import Weights, correction_round, dequantized_weights, replay_inputs
    from dump_fixtures import load_fixture, target_weights

    torch.set_num_threads(6)
    w = Weights.draft(model)
    target_bf = target_weights(target_dir)
    target = {"embed.weight": target_bf["embed.weight"], "head.weight": target_bf["head.weight"].float()}
    weights = ChainMap(dequantized_weights(w, matrices), w)
    with torch.inference_mode():
        for path in paths:
            fx = load_fixture(path)
            metadata = json.loads((path / "manifest.json").read_text())
            if "target_tokens" not in fx or "prompt_ids" not in metadata:
                raise ValueError(f"{path}: need greedy target_tokens and prompt_ids for calibration")
            probes = correction_round(weights, target, *replay_inputs(w, target, fx), logits=True)
            for row in decisions(probes, fx["target_tokens"], metadata["prompt_ids"]):
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    from hc_mxfp4 import HC
    from inspect_checkpoint import DEFAULT_MODEL
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("record", help="emit conditional-label JSONL from real verifier captures")
    collect.add_argument("fixtures", nargs="+", type=Path)
    collect.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    collect.add_argument("--target", type=Path, required=True, help="directory with BF16 embed and head shards")
    collect.add_argument("--hc-matrices", choices=HC, nargs="+", default=[])
    calibrate = commands.add_parser("fit", help="fit on train and report held-out equal-width reliability bins")
    calibrate.add_argument("training", type=Path)
    calibrate.add_argument("--eval", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "record":
        record(args.fixtures, args.model, args.target, args.hc_matrices)
    else:
        print(json.dumps(fit_report(args.training, args.eval), indent=2))
