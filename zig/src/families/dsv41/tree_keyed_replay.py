"""Rebuild anonymized T=2 timing and acceptance counts from the Spark TP2 capture."""

import argparse
import hashlib
import heapq
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import torch
from tree_cuda_test import replay_tensor, replay_tensor_header
from tree_depth_replay import CURVES

MASK = (1 << 64) - 1
Q = 1 << 35


def mix(x):
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & MASK
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & MASK
    return x ^ (x >> 31)


@lru_cache(maxsize=300000)
def gumbel(seed, pos, token, bits=53):
    x = mix(mix((seed + 0x9E3779B97F4A7C15) & MASK) ^ (pos * 0xD1B54A32D192ED03 & MASK))
    u = ((mix(x ^ token) >> (64 - bits)) + 0.5) * 2**-bits
    return -math.log(-math.log(u)) if u < 1 else math.inf


def read(path, keys):
    with path.open("rb") as f:
        h = replay_tensor_header(f)
        return [replay_tensor(f, h, k) for k in keys]


def frames(rep, shard, split):
    weights = read(
        shard, ["mtp.2.markov_head." + s + ".weight" for s in ("head", "embed")]
    )
    manifest = json.loads((rep / "manifest.json").read_text())
    assert manifest["depth"] == 2 and manifest["source"] == "spark-tp2"
    for name, x in zip(("head", "embed"), weights):
        assert (
            hashlib.sha256(x.view(torch.uint8).numpy()).hexdigest()
            == manifest[name + "_sha256"]
        )
    head, embed = [x.half().cuda() for x in weights]
    meta = json.loads((rep / split / "manifest.json").read_text())["frames"]
    out = []
    observed = {}
    for m in meta:
        base, root, ids, logits, target, draft = read(
            rep / split / m["file"],
            [
                "base",
                "tokens",
                "top_ids",
                "top_logits",
                "teacher_argmax",
                "draft_input_tokens",
            ],
        )
        base = base.cuda()
        n = m["valid_slots"]
        root = root[0].item()
        assert draft[:n].tolist() == [root] + target[: n - 1].tolist()
        for d in range(n):
            top = sorted(
                zip(ids[d].tolist(), logits[d].tolist()), key=lambda z: (-z[1], z[0])
            )[:20]
            assert target[d].item() == top[0][0]
            key = m["session"], m["q"] + d + 1
            assert key not in observed
            observed[key] = draft[d].item(), top
        # Markov dependence is only on the previous token. Enumerate every
        # reachable top-four continuation, including all off-primary parents.
        layers = []
        parents = [root]
        for d in range(5):
            x = base[d] + (embed[parents] @ head.T).float()
            v, t = x.topk(5)
            if (v[:, 3] == v[:, 4]).any():
                t = torch.argsort(x, stable=True, descending=True)[:, :5]
                v = x.gather(-1, t)
            # Preserve the small residual mass when the leading logit dominates.
            z = torch.logsumexp(x.double(), dim=1)
            rows = {
                p: sorted(
                    zip(tok[:4], (v0 - lse for v0 in val[:4])),
                    key=lambda a: (-a[1], a[0]),
                )
                for p, tok, val, lse in zip(parents, t.tolist(), v.tolist(), z.tolist())
            }
            layers.append(rows)
            parents = sorted({k for r in rows.values() for k, v in r})
        out.append((m["session"], m["q"], root, layers))
    # No interpolation across an uncaptured bonus or a session boundary.
    for session, q, root, layers in out:
        targets = []
        prev = root
        for pos in range(q + 1, q + 6):
            if (session, pos) not in observed:
                break
            original, top = observed[session, pos]
            assert original == prev
            targets.append(top)
            prev = top[0][0]
        yield q, root, layers, targets


def future(frame, seed, temp):
    q, _, _, targets = frame
    path = ()
    for pos, top in enumerate(targets, q + 1):
        weights = [math.exp((z - top[0][1]) / temp) for _, z in top]
        cut = sum(weights) * 0.95
        best = -math.inf
        for (i, z), w in zip(top, weights):
            score = z / temp + gumbel(seed, pos, i)
            if score > best:
                best, token = score, i
            cut -= w
            if cut <= 0:
                break
        path += (token,)
        if token != top[0][0]:
            break
    return path


def keyed(row, seed, pos, temp, d):
    vals = []
    for i, z in row:
        g = gumbel(seed, pos, i, 23) - 0.577
        s = (0.84 - 0.03 * d) * z + temp * ((0.65 - 0.1 * d) * g - 0.30 * max(0, g - 2))
        vals.append((i, math.exp(s)))
    tail = max(0, 1 - sum(math.exp(v) for i, v in row))
    outside = tail / max(tail, 2**-10) ** 0.25
    n = sum(v for i, v in vals) + outside * math.exp(
        0.25 + 0.24 * d + 0.8 * (temp - 0.7)
    )
    return [(i, v / n) for i, v in sorted(vals, key=lambda a: -a[1])]


def tree(frame, seed, temp, condition):
    q, root, layers, _ = frame
    todo = [(-1.0, ())]
    nodes = []
    while todo and len(nodes) < 9:
        a, p = heapq.heappop(todo)
        nodes.append((-round(-a * Q), p))
        d = len(p)
        if d < len(layers):
            row = layers[d][p[-1] if p else root]
            probs = (
                keyed(row, seed, q + d + 1, temp, d)
                if condition
                else [(i, math.exp(z)) for i, z in row]
            )
            for i, v in probs[:3]:
                if -a * v >= 0.15:
                    heapq.heappush(todo, (a * v, p + (i,)))
    return nodes[1:]


def choose(trees, scan):
    n = len(trees)
    val = n * Q
    pool = sorted((v, s, p) for s, t in enumerate(trees) for v, p in t)[: 16 - n]
    rate = 70 if n == 1 else 105
    best = val * 100000 - rate * Q * CURVES[1][n - 1]
    end = 0
    for j, (neg, _, _) in enumerate(pool, 1):
        if not scan and -neg * (3434 + 313 * (n + j - 2)) <= val * 313:
            break
        val -= neg
        util = val * 100000 - rate * Q * CURVES[1][n + j - 1]
        if not scan or util > best:
            best, end = util, j
    selected = [{()} for _ in trees]
    for v, s, p in pool[:end]:
        selected[s].add(p)
    return selected, n + end


def reward(t, p):
    return max(len(k) for k in t if k == p[: len(k)]) + 1


def replay(data, ns, temp, seeds, condition=True, scan=True):
    hist = defaultdict(lambda: [0] * 4)
    for seed in seeds:
        for i in range(len(data)):
            batch = [data[(i + len(data) * k // ns) % len(data)] for k in range(ns)]
            old, r = choose(
                [tree(f, seed + k, temp, False) for k, f in enumerate(batch)], False
            )
            new, m = choose(
                [tree(f, seed + k, temp, condition) for k, f in enumerate(batch)], scan
            )
            h = hist[r, m]
            h[0] += 1
            for k, (f, c, t) in enumerate(zip(batch, old, new)):
                p = future(f, seed + k, temp)
                low, alt = reward(c, p), reward(t, p)
                # Beyond the last known pick, maximize additional old hits
                # minus additional new hits on the SAME possible continuation.
                loss = max(
                    [0]
                    + [
                        len(z) + 1 - low - reward(t, z) + alt
                        for z in c
                        if len(z) > len(p) and z[: len(p)] == p
                    ]
                )
                h[1] += low
                h[2] += alt
                h[3] += loss
    return sorted([i, j, *v] for (i, j), v in hist.items())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture", type=Path)
    ap.add_argument("shard", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", choices=["train", "val"], default="val")
    ap.add_argument("--ablate", action="store_true")
    args = ap.parse_args()
    data = list(frames(args.capture, args.shard, args.split))
    seeds = range(40, 72 if args.split == "val" else 48)
    receipt = {}
    for n in (1, 2):
        for temp in (0.7, 1.0):
            arms = [(True, True)]
            if args.ablate:
                arms.extend([(False, True), (True, False)])
            for condition, scan in arms:
                key = f"{n}/{temp}/{int(condition)}/{int(scan)}"
                receipt[key] = replay(data, n, temp, seeds, condition, scan)
                print(key, flush=True)
    args.out.write_text(
        "{\n"
        + ",\n".join(
            "  " + json.dumps(k) + ": " + json.dumps(v, separators=(",", ":"))
            for k, v in receipt.items()
        )
        + "\n}\n"
    )
