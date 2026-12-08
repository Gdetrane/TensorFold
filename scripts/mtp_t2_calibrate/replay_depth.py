"""Replay fixed draft anchors from a Spark v2 capture. Print JSON; no serving endpoint.

The capture censors labels past the first disagreement, short grant or commit
cut. A disagreement identifies the entire prefix length. An all-matching
short label is only a lower bound. Counts below describe continuing-decode
opportunities (one correction/bonus); they do not simulate new anchor states.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file

from markov import math_setup, rollout, stock, tensor_digest


@dataclass(frozen=True)
class Frame:
    session: int
    q: int
    lower: int
    upper: int
    valid: int


def accepted(proposals, labels):
    for i, (proposal, target) in enumerate(zip(proposals, labels)):
        if proposal != target:
            return i, i
    return len(labels), len(proposals)


@torch.inference_mode()
def frames(path, head, embedding, digests):
    manifest = json.loads((path / "manifest.json").read_text())
    if (manifest["schema"], manifest["depth"], manifest["has_base"]) != ("dspark-t2-replay-v2", 2, True):
        raise ValueError("need a T=2 v2 capture with both pre-Markov logit halves")
    if (manifest["head_sha256"], manifest["embed_sha256"]) != digests:
        raise ValueError("Markov table digest mismatch")
    series = []
    verified_ids = 0
    rows = sorted(manifest["frames"], key=lambda r: r["pass_step"])
    for off in range(0, len(rows), 8):
        batch = rows[off:off+8]
        data = [load_file(path / r["file"]) for r in batch]
        base = torch.stack([f["base"] for f in data]).to(head.device)
        if not base.isfinite().all():
            raise ValueError("nonfinite pre-Markov logit")
        tokens = torch.stack([f["tokens"] for f in data]).to(device=head.device, dtype=torch.long)
        proposals = rollout(base, tokens, head, embedding).tolist()
        for r, f, predicted in zip(batch, data, proposals, strict=True):
            ids = f["draft_input_tokens"].tolist()
            n = int(f["valid_slots"])
            labels = f["target_tokens"].tolist()
            if (not 1 <= n <= 5 or n != r["valid_slots"] or any(t < 0 for t in labels[:n])
                    or any(t != -1 for t in labels[n:]) or int(f["tokens"][0]) != ids[0]):
                raise ValueError(f"misaligned supervision in {r['file']}")
            for idx, token in enumerate(ids[1:]):
                if token >= 0:
                    if token != predicted[idx]:
                        raise ValueError(f"stock Markov proposal differs in {r['file']} slot {idx}")
                    verified_ids += 1
            lo, hi = accepted(predicted, labels[:n])
            series.append(Frame(r["session"], r["q"], lo, hi, n))
    return series, verified_ids


def verify_ms(rows):
    # draft.zig r28_t2_round_ms, measured R2..6; the runtime extends its last slope.
    measured = (27.6, 32., 36., 39.9, 45.4, 49.5)
    return measured[rows-1] if rows <= 6 else measured[-1] + (rows-6) * 4.1


def simulate(series, copies, depth, tau=None, pass_ms=5.0):
    # EWMA of observed conditional hits/trials per session. A rejected token
    # ends the trial; deeper, unverified predictions cannot update the estimate.
    state = {}
    low = high = granted = 0
    verify_total = 0.0
    for f in series:
        hits, trials = state.get(f.session, (3., 4.))
        k = depth
        if tau is not None:
            p = hits / trials
            k = max(1, sum(p**j >= tau for j in range(1, depth+1)))
        seen = min(k, f.lower)
        failed = int(k > seen and f.lower == f.upper)
        state[f.session] = (hits * .875 + seen, trials * .875 + seen + failed)
        low += seen
        high += min(k, f.upper)
        granted += k
        verify_total += verify_ms(copies * (k+1))
    rounds = len(series)
    def rate(accepted_count, overhead):
        return round(copies * (rounds + accepted_count) * 1000 / (verify_total + rounds * overhead), 4)

    return dict(anchors=rounds, granted=granted, accepted=[low, high],
                wasted=[granted-high, granted-low], # per logical stream over these anchors
                tok_s=[rate(x, pass_ms) for x in (low, high)],
                tok_s_4_to_6_ms=[rate(low, 6), rate(high, 4)])


def report(series, ids):
    result = {}
    for split, rows in series.items():
        fixed = {str(c): {str(k): simulate(rows, c, k) for k in range(1, 6)} for c in (1, 4)}
        # Exact paired comparisons use the same fully identified observations
        # at every k. Right-censored rewards cannot feed an online policy.
        known = [f for f in rows if f.lower == f.upper]
        exact = {str(c): {str(k): simulate(known, c, k) for k in range(1, 6)} for c in (1, 4)}
        rolling = {}
        for c in (1, 4):
            cap = min(5, 16 // c - 1)  # default 16-row verify budget
            rolling[str(c)] = {str(tau): simulate(known, c, cap, tau)
                               for tau in (0., .1, .2, .3, .4, .5, .6)}
        result[split] = dict(frames=len(rows), sessions=len({f.session for f in rows}),
                             valid_slots=sum(f.valid for f in rows), checked_proposal_ids=ids[split],
                             q_range=[min(f.q for f in rows), max(f.q for f in rows)],
                             censored=len(rows)-len(known), fixed=fixed, exact=exact, rolling=rolling)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True, help="frozen Python engine supplying native Markov bias")
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine / "src"))
    math_setup()
    h, e = stock(args.stock)
    digests = tensor_digest(h), tensor_digest(e)
    h, e = h.cuda(), e.cuda()
    series, ids = {}, {}
    for split in ("train", "val"):
        series[split], ids[split] = frames(args.replay / split, h, e, digests)
    series["all"] = sorted(series["train"] + series["val"], key=lambda f: (f.session, f.q))
    ids["all"] = sum(ids.values())
    print(json.dumps(report(series, ids), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
