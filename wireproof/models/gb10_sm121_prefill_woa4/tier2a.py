"""Generate offline lane requests or grade the 352-row phase from saved stdout."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

HEIGHTS = [352] * 32
EDGES = [255, 256, 257, 288, 319, 351, 352, 353, 383, 384, 385, 2048, 2400]
ORDER = "ABBA" * 3


def generate(sizes):
    return [
        dict(name=f"woa-{i}-{m}", prompt=[1000 + (7919*i + 257*j) % 29000 for j in range(m)],
             max_tokens=2, loop_depth=1, temperature=0, seed=42)
        for i, m in enumerate(sizes)
    ]


def read_run(root, tag, rank):
    path = root / f"{tag}.{rank}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if any("error" in row or row.get("rank") != rank for row in rows):
        raise ValueError(f"{path} contains an error or the wrong rank")
    phase, = [row for row in rows if "prefill_phases_ms" in row]
    ms = phase["prefill_phases_ms"]["a_woa"]
    if phase["chunks"] != len(HEIGHTS) or not math.isfinite(ms) or ms <= 0:
        raise ValueError(f"invalid phase measurement in {path}")
    if rank == 0:
        expected = [r["name"] for r in generate(HEIGHTS)]
        prompts = [r for r in rows if "prompt_tokens" in r]
        if [r["name"] for r in prompts] != expected or any(
            r["prompt_tokens"] != 352 or r["cached"] or r["restored"] for r in prompts
        ):
            raise ValueError(f"unexpected workload in {path}")
        if [r["name"] for r in rows if "reply" in r] != expected:
            raise ValueError(f"incomplete workload in {path}")
    return ms


def grade(root):
    passed = True
    for rank in [0, 1]:
        ms = [read_run(root, f"{i:02}{arm}", rank) for i, arm in enumerate(ORDER)]
        # Each A/B and B/A pair contributes one relative latency.
        ratios = [ms[b] / ms[a] for i in range(0, len(ms), 4)
                  for a, b in ((i, i+1), (i+3, i+2))]
        ok = median(ratios) <= 0.90 and sum(r < 1 for r in ratios) >= 5
        print(json.dumps(dict(rank=rank, a_woa_ms=ms, paired_ratios=ratios,
                              median_ratio=median(ratios), phase_pass=ok)))
        passed &= ok
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["phase", "edges", "grade"])
    parser.add_argument("directory", nargs="?", type=Path)
    args = parser.parse_args()
    if args.mode == "grade":
        if args.directory is None:
            parser.error("grade needs the directory of paired rank logs")
        raise SystemExit(0 if grade(args.directory) else 1)
    print(json.dumps(dict(requests=generate(HEIGHTS if args.mode == "phase" else EDGES))))
