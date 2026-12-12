"""Offline r53 sensitivity analysis on DSpark T2 captures.

Neither Markov weights nor targets for hypothetical histories are required.
We vary a proxy for the proposal distribution and bound the reward beyond
the first sampled divergence. T1 reuses the same contexts at T1 prices.
"""
import argparse
import json
import math
from pathlib import Path

import torch

from tree_cuda_test import DEPTH_PRICES, F, replay_tensor, replay_tensor_header

# Measured verify times in 10 us, before the 350 pass and 70 tree charge.
CURVES = (
    (2280, 2523, 2770, 3116, 3321, 3617, 3750, 3887, 4296, 4987, 4913, 5263, 5506, 5988, 6185, 6400),
    (2900, 3327, 3756, 4241, 4365, 4692, 5140, 5589, 5775, 6148, 6535, 6522, 7040, 7170, 7541, 7808),
)
LEGACY = (3434, 313)


def target_dist(ids, logits):
    top = sorted(zip(ids, logits), key=lambda x: (-x[1], x[0]))[:20]
    weights = [math.exp((z - top[0][1]) / 0.7) for _, z in top]
    cutoff = 0.95 * sum(weights)
    kept = {}
    total = 0
    for (token, _), w in zip(top, weights):
        kept[token] = w
        total += w
        if total >= cutoff:
            break
    return {i: w / total for i, w in kept.items()}


def load_frames(root):
    # Do not stitch across an unrecorded bonus, or condition on success
    # through all five slots. Bound missing continuations below.
    frames = []
    for path in sorted(root.glob("frame-*.safetensors")):
        with path.open("rb") as f:
            h = replay_tensor_header(f)

            def read(name):
                return replay_tensor(f, h, name)

            n = read("valid_slots").item()
            ids = read("top_ids").tolist()
            logits = read("top_logits").tolist()
            target = read("teacher_argmax").tolist()[:n]
            assert target == read("target_tokens").tolist()[:n] and n > 0
            draft = read("draft_input_tokens").tolist()
            prob, tok = read("base").softmax(1).topk(4)
            obs = [(y, target_dist(i, z)) for y, i, z in zip(target, ids, logits)]
            frames.append((obs, draft[1:], tok.tolist(), prob.tolist()))
    return frames


def frontier(frame, aligned):
    """Return one stream's best-first prefix and sampled reward bounds.

    Use base softmax scores. In the aligned scenario give the top score to
    the recorded primary token wherever the recorded chain is available.
    The raw scenario uses unmodified base predictions. Neither reconstructs
    conditional Markov logits on branches.
    """
    future, draft, tokens, probs = frame
    queue = []
    nodes = []
    # cumulative score, teacher prefix, primary prefix, target reach, depth, parent
    state = (1., True, True, 1., 0, -1)
    while len(nodes) < 15:
        score, exact, primary, reach, depth, parent = state
        if depth < 5 and score >= 0.05:
            order = tokens[depth]
            stock = draft[depth] if depth < len(draft) else -1
            if aligned and primary and stock >= 0:
                order = [stock] + [x for x in order if x != stock]
            truth, target = future[depth] if depth < len(future) else (-1, {})
            for token, p in zip(order[:3], probs[depth]):
                gain = F(score * p).value
                mass = reach * target.get(token, 0) if exact else 0
                queue.append((gain, exact and token == truth, primary and token == stock,
                              mass, depth + 1, parent))
        if not queue:
            break
        j = max(range(len(queue)), key=lambda i: queue[i][0])
        gain, exact, primary, mass, depth, parent = queue.pop(j)
        nodes.append((gain, exact and depth < len(future), mass, depth, parent))
        state = (gain, exact, primary, mass, depth, len(nodes) - 1)
    return nodes


def reward(nodes, start=None):
    # Reward from nodes[start:] including the root only for whole trees.
    # After an unknown conditional the sampler can hit at most the
    # longest remaining path. Charge each such subtree at its first gap.
    tail = [0] * len(nodes)
    lo = hi = float(start is None)
    for i in reversed(range(len(nodes))):
        _, known, mass, _, parent = nodes[i]
        credit = int(start is None or i >= start)
        if parent >= 0:
            tail[parent] = max(tail[parent], credit + tail[i])
        lo += mass * credit
        hi += mass * (credit if known else credit + tail[i])
    return lo, hi


def select(batch, price, steps=5, cap=8, tau=0.15):
    base, delta = price
    rows = len(batch)
    expected = rows << 35
    sizes = [0] * rows
    choices = [[v for v in nodes if v[3] <= steps][:cap] for nodes in batch]
    scores = [(node[0], s) for s, nodes in enumerate(choices) for node in nodes]
    for gain, s in sorted(scores, key=lambda x: (-x[0], x[1])):
        g = round(gain * 2**35)
        if rows == 16 or gain < F(tau).value or g * (base + (rows-1)*delta) <= expected * delta:
            break
        sizes[s] += 1
        rows += 1
        expected += g
    return rows, [nodes[:n] for nodes, n in zip(choices, sizes)]


def evaluate(batches, phase, price, **kwargs):
    rows = cost = linear = lower = upper = 0
    removed_lo = removed_hi = 0
    paired = not kwargs and price[1]*LEGACY[0] >= price[0]*LEGACY[1]
    for batch in batches:
        r, chosen = select(batch, price, **kwargs)
        if paired:
            _, old = select(batch, LEGACY)
        for i, kept in enumerate(chosen):
            lo, hi = reward(kept)
            lower += lo
            upper += hi
            if paired and len(old[i]) != len(kept):
                assert old[i][:len(kept)] == kept
                lo, hi = reward(old[i], len(kept))
                removed_lo += lo
                removed_hi += hi
        rows += r
        cost += CURVES[phase][r-1] + 420
        b, d = DEPTH_PRICES[phase]
        linear += b + (r-1)*d
    return dict(lower=lower, upper=upper, cost=cost, affine=linear, rows=rows,
                removed=(removed_lo, removed_hi) if paired else None)


def pct(ratio):
    return round(100 * (ratio - 1), 5)


def report(frames, split, aligned):
    trees = [frontier(frame, aligned) for frame in frames]
    n = len(trees)
    for s in (1, 2, 4):
        # Paired circular offsets avoid consecutive rounds in one batch.
        batches = [[trees[(i + j * n // s) % n] for j in range(s)] for i in range(n)]
        for phase, price in enumerate(DEPTH_PRICES):
            ref = evaluate(batches, phase, LEGACY)
            cases = {"depth": {}, "steps4": {"steps": 4}, "cap12": {"cap": 12},
                     "tau10": {"tau": 0.1}, "tau20": {"tau": 0.2}}
            # Larger assumed fixed overhead changes the decision only.
            # Continue scoring all alternatives against the same table.
            cases["base_plus_280"] = {"price": (price[0]+280, price[1])}
            if s == 4:
                for pct_extra in (25, 50, 75, 100):
                    d = round((100 + pct_extra) * price[1] / 100)
                    cases[f"sharp{pct_extra}"] = {"price": (price[0], d)}
            for label, kwargs in cases.items():
                res = evaluate(batches, phase, kwargs.pop("price", price), **kwargs)
                out = dict(split=split, proxy="aligned" if aligned else "raw", S=s, T=phase+1,
                           policy=label, n=n, r52_rows=round(ref["rows"]/n, 4),
                           rows=round(res["rows"]/n, 4), r52_lo=round(ref["lower"]/n, 4),
                           r52_hi=round(ref["upper"]/n, 4))
                speed = ref["cost"] / res["cost"]
                for key in ("lower", "upper"):
                    out[key] = pct(res[key] / ref[key] * speed)
                out["affine"] = pct(res["lower"] / ref["lower"] * ref["affine"] / res["affine"])
                # For nested trees, retained reward A is shared. In A/(A+X)
                # the lower bound uses the maximum possible removed reward X.
                if res["removed"] is not None:
                    lo, hi = res["removed"]
                    out["worst"] = pct(speed * res["lower"] / (res["lower"] + hi))
                    out["best"] = pct(speed * res["upper"] / (res["upper"] + lo))
                    assert out["worst"] <= min(out["lower"], out["upper"])
                    assert max(out["lower"], out["upper"]) <= out["best"]
                print(json.dumps(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    manifest = json.loads((args.replay / "manifest.json").read_text())
    assert manifest["depth"] == 2 and manifest["has_base"]
    for split in ("val", "train"):
        frames = load_frames(args.replay / split)
        assert len(frames) == manifest["splits"][split]["frames"]
        for aligned in (False, True):
            report(frames, split, aligned)
