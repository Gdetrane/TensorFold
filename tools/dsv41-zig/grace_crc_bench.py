"""Grade the standalone Grace spill test log. Use --host for the sliced fallback."""
import argparse
import csv
import re
from fractions import Fraction
from pathlib import Path
from statistics import median


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def parse(text, host):
    scans = ("sliced", "sliced") if host else ("sliced", "pmull", "crc32")
    require(re.search(r"^All \d+ tests passed\.$", text, re.M), "incomplete test run")
    samples = {}
    for line in text.splitlines():
        # The Zig runner writes the test name before the first measurement.
        if "grace_" not in line:
            continue
        kind, *parts = line.split("grace_", 1)[1].split()
        fields = dict(p.split("=") for p in parts)
        if kind == "scan":
            index = int(fields["index"])
            require(0 <= index < len(scans) and fields["backend"] == scans[index], line)
            size = 0
        else:
            index = ("false", "true").index(fields["arm"])
            size = int(fields["blocks"])
        key = kind, size, int(fields["round"]), index
        require(key not in samples and int(fields["ns"]) > 0, line)
        samples[key] = int(fields["ns"])
    rows = []
    for kind, sizes in (("scan", (0,)), ("write", (22, 32)), ("restore", (4, 22, 32, 44, 164))):
        for size in sizes:
            count = len(scans) if kind == "scan" else 2
            for r in range(10):
                values = [samples.pop((kind, size, r, i)) for i in range(count)]
                rows.append((kind, size, r, *values, *([None] if count == 2 else [])))
    require(not samples, "unexpected measurements")
    return rows


def grade(rows, host):
    failed = []
    for kind, size in dict.fromkeys(row[:2] for row in rows):
        pairs = [row[3:] for row in rows if row[:2] == (kind, size)]
        off, on, serial = zip(*pairs)
        delta = median(Fraction(a - b, a) for a, b, _ in pairs)
        print(f"{kind:7} {size:3} blocks  {median(off)/1e6:8.3f} -> {median(on)/1e6:8.3f} ms  "
              f"paired reduction {float(delta):7.2%}  wins {sum(b < a for a, b, _ in pairs)}/10")
        if kind == "scan":
            print(f"  candidate {6_684_672 / median(on):.3f} GB/s")
            if not host:
                print(f"  CRC-only {6_684_672 / median(serial):.3f} GB/s")
                if 2 * delta < 1 or median(on) > median(serial):
                    failed.append("PMULL scan")
            continue
        if host and kind == "restore":  # Both arms use the same reader.
            continue
        minimum_percent = 10 if kind == "write" else 5 if size in (22, 32) else 0
        if 100 * delta < minimum_percent or (not host and 100 * max(on) > 105 * max(off)):
            failed.append(f"{kind} {size}")
    require(not failed, f"failed gates {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--host", action="store_true")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = parse(args.log.read_text(), args.host)
    if args.csv:
        with args.csv.open("w", newline="") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(("kind", "blocks", "round", "off_ns", "on_ns", "crc_only_ns"))
            writer.writerows(rows)
    grade(rows, args.host)
