"""Generate paired spill requests or grade captured tf-dsv41-lanes logs offline."""
import json
import random
import sys
from math import ceil
from pathlib import Path
from statistics import median

BLOCKS = (4, 22, 32, 44, 164)
REPEATS = 4
ARMS = (0, 1, 1, 0) * 3


def fixture():
    requests = []
    for blocks in BLOCKS:
        rng = random.Random(54 + blocks)
        tokens = [rng.randrange(256, 4096) for _ in range(blocks * 2048 + 512)]
        for rep in range(REPEATS + 1):
            requests.append(dict(name=f"b{blocks}-{rep}", prompt=tokens, max_tokens=16,
                                 temperature=0, seed=54, loop_depth=2, drop_memory=rep != 0))
    json.dump({"requests": requests}, sys.stdout, separators=(",", ":"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def leg(root, index):
    tag = f"leg{index}"
    records = {}
    stats = {}
    for rank in (0, 1):
        for line in (root / f"{tag}.{rank}.jsonl").read_text().splitlines():
            row = json.loads(line)
            require(row.get("rank") == rank and not {"error", "restore_refused"} & row.keys(), line)
            if "spill" in row:
                stats[rank] = row["spill"]
            if "request" in row:
                rec = records.setdefault(row["request"], {})
                for field in ("restore_ns", "restore", "restored", "token_sha"):
                    require(field not in rec or field not in row, f"{tag} duplicate {field}")
                rec.update(row)
    expected = REPEATS * len(BLOCKS)
    require(stats[0]["disk_hits_committed"] == expected and
            stats[0]["restored_tokens"] == sum(BLOCKS) * 2048 * REPEATS and
            stats[1]["reads"] >= expected, f"{tag} missing durable hits")
    for rank, fields in enumerate((("failed", "restores_failed", "presence_refused"),
                                   ("failed", "read_failed", "skipped"))):
        require(all(stats[rank][key] == 0 for key in fields), f"{tag} rank {rank} {stats[rank]}")
    prompts, decode = {}, {}
    for line in (root / f"{tag}.0.err").read_text().splitlines():
        if line.startswith('{"prompt_logits"'):
            row = json.loads(line)
            prompts[row["prompt_logits"]] = row["sha256"]
        if line.startswith('{"decode_logits"'):
            row = json.loads(line)
            decode.setdefault(row["decode_logits"], {})[row["position"]] = row["sha256"]
    times, hashes = {}, {}
    require(len(records) == len(BLOCKS) + expected, f"{tag} incomplete requests")
    for i, blocks in enumerate(BLOCKS):
        times[blocks] = []
        for rep in range(REPEATS + 1):
            name = f"b{blocks}-{rep}"
            rec = records[i * (REPEATS + 1) + rep]
            at = blocks * 2048 if rep else 0
            require(rec["name"] == name and rec["restored"] == at and
                    rec["prompt_tokens"] == blocks * 2048 + 512, f"{tag} wrong prefix {name}")
            if rep:
                require(rec["restore"] == "adopted" and rec["at"] == at and rec["restore_ns"] > 0,
                        f"{tag} failed restore {name}")
                times[blocks].append(rec["restore_ns"])
            require(rec["tokens"] > 1 and len(decode.get(name, {})) >= rec["tokens"] - 1,
                    f"{tag} incomplete decode logits {name}")
            hashes[name] = (prompts[name], decode[name], rec["token_sha"], rec["reply"])
            require(hashes[name] == hashes[f"b{blocks}-0"], f"{tag} replay drift {name}")
    return times, hashes


def grade(root):
    times = {n: [[], []] for n in BLOCKS}
    reference = None
    for i, arm in enumerate(ARMS):
        sample, hashes = leg(root, i)
        if reference is None:
            reference = hashes
        require(hashes == reference, f"leg{i} cross-run drift")
        for n in BLOCKS:
            times[n][arm].extend(sample[n])
    for n, (off, on) in times.items():
        gains = [1 - b / a for a, b in zip(off, on, strict=True)]
        p95 = ceil(0.95 * len(on)) - 1
        print(f"{n*2048} tokens, median {median(off)/1e6:.3f} -> {median(on)/1e6:.3f} ms, "
              f"paired reduction {median(gains):.2%}, p95 {sorted(off)[p95]/1e6:.3f} -> "
              f"{sorted(on)[p95]/1e6:.3f} ms")
        require(median(gains) >= (0.05 if n in (22, 32) else 0) and
                sorted(on)[p95] <= sorted(off)[p95], f"latency gate failed at {n} blocks")


if __name__ == "__main__":
    if sys.argv[1:] == ["fixture"]:
        fixture()
    elif len(sys.argv) == 3 and sys.argv[1] == "grade":
        grade(Path(sys.argv[2]))
    else:
        sys.exit("usage: spill_crc_probe.py fixture | grade LOG_DIR")
