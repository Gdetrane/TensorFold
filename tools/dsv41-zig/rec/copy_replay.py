"""Prepare predicted IDs from tf-dsv41-lanes serial output and qualify a TP2 replay."""
import argparse
import json
from pathlib import Path


def load_log(path, serial=False):
    replies, prompts, positions, widths = {}, {}, {}, set()
    for line in path.read_text().splitlines():
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        if "error" in row or "follow_refused" in row:
            raise ValueError(f"{path}: {row}")
        if "reply" in row:
            name = row["name"]
            if name in replies or not row["equal"]:
                raise ValueError(f"{path}: duplicate or failed reply {name!r}")
            replies[name] = (row["reply"], row["reason"])
        if "prompt_logits" in row or "decode_logits" in row:
            digest = row["sha256"]
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"{path}: invalid SHA-256 digest")
        if "prompt_logits" in row:
            prompts[row["prompt_logits"]] = row["sha256"]
        if "decode_logits" in row:
            if serial and (row["rows"] != 1 or row["copy"]):
                raise ValueError(f"{path}: the serial baseline contains speculative rows")
            key = row["decode_logits"], row["position"]
            positions[key] = row["sha256"]
            if row["copy"]:
                widths.add(row["rows"])
    if not replies:
        raise ValueError(f"{path}: missing replies")
    return replies, prompts, positions, widths


def prepare(args):
    replies, _, _, _ = load_log(args.serial, serial=True)
    fixture = json.loads(args.requests.read_text())
    for req in fixture["requests"]:
        reply, _ = replies[req["name"]]
        predicted = reply.copy()
        if args.reject is not None:
            if not 0 <= args.reject < len(reply):
                raise ValueError("reject offset outside recorded reply")
            # Pick a valid vocabulary ID so the rejected proposal is verifiable.
            predicted[args.reject] = 1 if predicted[args.reject] == 0 else 0
        req["prediction"] = req["prompt"][-64:] + predicted
    args.output.write_text(json.dumps(fixture) + "\n")


def check(args):
    baseline, prefills, expected, _ = load_log(args.serial, serial=True)
    actual, got_prefills, got, widths = load_log(args.candidate)
    if actual != baseline or prefills != got_prefills or set(prefills) != set(baseline):
        raise ValueError("reply tokens, finish reasons or full prompt logits differ or are missing")
    for name, (reply, _) in baseline.items():
        positions = sorted(p for n, p in expected if n == name)
        if len(positions) != len(reply) - 1 or any(b != a + 1 for a, b in zip(positions, positions[1:])):
            raise ValueError(f"{name}: serial trace is missing committed decode positions")
        for p in positions:
            if expected[name, p] != got.get((name, p)):
                raise ValueError(f"{name}: full logits differ or are missing at position {p}")
    if args.width not in widths:
        raise ValueError(f"no copy round at requested width {args.width}; saw {sorted(widths)}")
    print(f"{len(baseline)} matched replies, {len(expected)} matched decode rows, copy widths {sorted(widths)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("requests", type=Path)
    p.add_argument("serial", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reject", type=int, help="zero-based reply token to deliberately propose incorrectly")
    c = commands.add_parser("check")
    c.add_argument("serial", type=Path)
    c.add_argument("candidate", type=Path)
    c.add_argument("--width", type=int, required=True)
    args = parser.parse_args()
    try:
        (prepare if args.command == "prepare" else check)(args)
    except (ValueError, KeyError) as err:
        parser.exit(1, f"{err}\n")
