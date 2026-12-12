"""Offline r51 reserve replay, optional raw-ID stall replay and historical text proxies."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
SUITES = {"aime60": 60, "gpqa198": 198}


# Only used to reproduce the calibration sweep. The default comes from Zig.
GRID = [
    dict(min_think=m, window=w, count=c)
    for m, w, c in [
        (4096, 2048, 18), (4096, 8192, 38), (6144, 8192, 31),
        (6144, 8192, 32), (6144, 8192, 33), (6144, 8192, 35),
        (7168, 8192, 31), (8192, 4096, 20), (8192, 8192, 26),
    ]
]


class Decision(NamedTuple):
    deadline: int
    tokens: int  # -1 when only length bounds are available
    stall: int
    stall_60: int
    stall_70: int
    close_len: int
    hesitation: int
    cue_hits: int
    grid: list[int]


def receipts(root, raw_ids):
    for suite, count in SUITES.items():
        folder = root / ("r51_" + suite)
        summary = json.loads((folder / "summary.json").read_text())
        data = (folder / "results.jsonl").read_bytes()
        if hashlib.sha256(data).hexdigest() != summary["results_jsonl_sha256"]:
            raise ValueError(f"{suite}: receipt digest mismatch")
        rows = list(map(json.loads, data.splitlines()))
        if len(rows) != count or len({r["id"] for r in rows}) != count:
            raise ValueError(f"{suite}: incomplete or duplicate receipts")
        for r in rows:
            cap = summary["max_tokens"]
            usage = r["usage"]
            length = r["finish_reason"] == "length"
            n = usage["reasoning_tokens"] - int(not length)
            if (r["finish_reason"] not in ("stop", "length") or n < 0 or
                    (length and not (n == usage["completion_tokens"] == cap and not r["answer_tail"]))):
                raise ValueError(f"unrecognized close state for {r['id']}")
            case = {"cap": cap, "n": n}
            ids = raw_ids[r["id"]] if raw_ids is not None else r.get("token_ids")
            if ids is not None:
                if (not isinstance(ids, list) or len(ids) != usage["completion_tokens"] or
                        (not length and (n >= len(ids) or ids[n] != 128822))):
                    raise ValueError(f"misaligned token IDs for {r['id']}")
                case["ids"] = ids[:n]
            yield "r51_" + suite, r, case


def text_case(row, cap):
    if not row["reasoning_content"]:
        raise ValueError("missing proxy reasoning")
    n = row["think_tokens"] - int(row["think_tokens"] < row["completion_tokens"])
    return {"n": n, "cap": cap, "text": row["reasoning_content"]}


def proxy(root, suffix=""):
    for suite, count in SUITES.items():
        path = root / (suite + suffix + "_rollouts.jsonl")
        rows = list(map(json.loads, path.read_bytes().splitlines()))
        if len(rows) != count * 6:
            raise ValueError(f"{suite}: incomplete proxy")
        for r in rows:
            yield "r32_" + suite + suffix, r, text_case(r, 16384)


def holdout(path):
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    if len(rows) != 37:
        raise ValueError("incomplete r43 holdout")
    for r in rows:
        attempt = r["attempts"][r["final_attempt"] - 1]
        if any(attempt[k] != r[k] for k in ("finish_reason", "think_tokens", "completion_tokens")):
            raise ValueError("r43 final attempt mismatch")
        yield "r43_aime37", r, text_case(r, attempt["max_tokens"])


def replay(args, cases):
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "input", Path(tmp) / "output"
        with src.open("w") as f:
            for _, _, row in cases:
                print(json.dumps(row, ensure_ascii=False), file=f)
        subprocess.run([
            args.zig, "run", "-O", "ReleaseSafe", "-lc", "--dep", "tokenizer", "--dep", "lanes",
            "-Mroot=tools/zig/replay_governor.zig", "-Mtokenizer=zig/src/core/tokenizer/tokenizer.zig",
            "-Mlanes=zig/src/core/lanes/lanes.zig", "--", args.tokenizer.resolve(), src, dst,
            json.dumps(GRID if args.hesitation_roc else []),
        ], cwd=ROOT, check=True)
        out = []
        for line in dst.read_text().splitlines():
            values = list(map(int, line.split()))
            out.append(Decision(*values[:8], values[8:]))
        return out


def summarize(group, rows):
    live = group.startswith("r51")
    measured = all(result.tokens >= 0 for _, _, result in rows)
    if not measured and any(result.tokens >= 0 for _, _, result in rows):
        raise ValueError(f"{group}: partial token ID coverage")
    out = {"suite": group, "rows": len(rows), "stall_source":
           ("engine_ids" if live else "retokenized_proxy") if measured else "length_bounds_only"}
    if not live:
        out["retokenized_length_mismatches"] = sum(c["n"] != res.tokens for _, c, res in rows)
    for kind in ("pass", "length", "wrong_stop"):
        subset = [(r, case, res) for r, case, res in rows if
                  ("pass" if r.get("passed", r.get("correct")) else
                   "length" if r["finish_reason"] == "length" else "wrong_stop") == kind]
        if not subset:
            continue
        result = {"n": len(subset), "reserve_fires": sum(c["n"] >= res.deadline for _, c, res in subset)}
        if live:
            ratios = [r["reasoning_chars"] / r["usage"]["reasoning_tokens"] for r, _, _ in subset]
            result["chars_per_reasoning_token"] = [round(min(ratios), 3), round(max(ratios), 3)]
            result["mean_wall_s"] = round(statistics.mean(r["wall_s"] for r, _, _ in subset), 3)
            if kind == "pass":
                result["last_close"] = max(c["n"] + 1 for _, c, _ in subset)
            if kind == "length":
                b = subset[0][1]["cap"]
                cut = subset[0][2].deadline
                cost = statistics.mean(r["usage"]["completion_tokens"] - r["usage"]["reasoning_tokens"]
                                       for r, _, _ in rows if r["passed"])
                result.update(deadline=cut, headroom=b - cut, pass_mean_answer=round(cost, 2),
                              projected_net_tokens=round(b - cut - cost, 2),
                              projected_net_s=round((b - cut - cost) * result["mean_wall_s"] / b, 2))
        if measured:
            for field in ("stall", "stall_60", "stall_70", "hesitation"):
                name = "stall_default" if field == "stall" else field
                result[name] = sum(getattr(res, field) > 0 for _, _, res in subset)
            result["cue_hits"] = sum(res.cue_hits for _, _, res in subset)
            result["hesitation_distinct_items"] = len({
                r.get("problem_id", r.get("id")) for r, _, res in subset if res.hesitation
            })
            result["hesitation_fits_reserve"] = sum(
                0 < res.hesitation <= res.deadline - res.close_len for _, _, res in subset
            )
            if kind == "length":
                for field in ("stall", "hesitation"):
                    room = [c["cap"] - getattr(res, field) - res.close_len
                            for _, c, res in subset if getattr(res, field)]
                    result[f"mean_{field}_headroom_on_hits"] = round(statistics.mean(room), 2) if room else None
        else:
            for field in ("stall", "hesitation"):
                result[f"{field}_fire_bounds"] = [0, sum(getattr(res, field) > 0 for _, _, res in subset)]
        out[kind] = result
    if measured and rows[0][2].grid:
        out["hesitation_roc"] = []
        for i, config in enumerate(GRID):
            fires = [r for r, _, res in rows if res.grid[i]]
            out["hesitation_roc"].append({
                **config,
                "pass_fires": sum(r.get("passed", r.get("correct")) for r in fires),
                "cap_fires": sum(r["finish_reason"] == "length" for r in fires),
            })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("r51", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--zig", default=os.environ.get("ZIG"), required="ZIG" not in os.environ)
    parser.add_argument("--r51-ids", type=Path, help="JSON object mapping each receipt id to full completion token IDs")
    parser.add_argument("--r32", type=Path, help="optional directory of historical *_rollouts.jsonl")
    parser.add_argument("--r32-t1", type=Path, help="separate stock control with *_t1_rollouts.jsonl")
    parser.add_argument("--r43-aime", type=Path, help="optional r43 AIME holdout JSONL, final attempts only")
    parser.add_argument("--hesitation-roc", action="store_true", help="compare warmup, window and count on observed tokens")
    args = parser.parse_args()
    cases = list(receipts(args.r51, json.loads(args.r51_ids.read_text()) if args.r51_ids else None))
    if args.r32:
        cases.extend(proxy(args.r32))
    if args.r32_t1:
        cases.extend(proxy(args.r32_t1, "_t1"))
    if args.r43_aime:
        cases.extend(holdout(args.r43_aime))
    groups = {}
    for (group, r, case), result in zip(cases, replay(args, cases), strict=True):
        groups.setdefault(group, []).append((r, case, result))
    if args.r32 and args.r32_t1:
        groups["r32_combined"] = [row for name, rows in groups.items() if name.startswith("r32_") for row in rows]
    print(json.dumps([summarize(k, v) for k, v in groups.items()], indent=2))


if __name__ == "__main__":
    main()
