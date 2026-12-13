"""Bit recurrence independent of Zig, plus a conditional wall-time envelope."""
import binascii
import csv
import hashlib
import itertools
import json
from fractions import Fraction
from statistics import median

MASK = 0xffffffff
BLOCK = 2048 * 890
SNAP = 6_684_672
# r54 paired restore medians supplied with the track, ns per checkpoint.
BASE = {4: 6_120_000, 22: 8_580_000, 32: 11_740_000, 44: 15_340_000, 164: 54_160_000}


def advance(x, bits):
    for _ in range(bits):
        x = (x >> 1) ^ (0xedb88320 if x & 1 else 0)
    return x


TABLE = [advance(x, 8) for x in range(256)]
K = [advance(1, n * 8 - 64) for n in (768, 512, 256)]


def clmul(x, y):
    result = 0
    while x:
        result ^= y << ((x & -x).bit_length() - 1)
        x &= x - 1
    return result


def raw(state, data):
    for b in data:
        state = (state >> 8) ^ TABLE[(state ^ b) & 255]
    return state


def group(state, data):
    merged = 0
    for i, k in enumerate(K):
        lane = raw(state if i == 0 else 0, data[i * 256:(i + 1) * 256])
        merged ^= clmul(lane, k)
    return advance(merged, 64) ^ raw(0, data[768:1024])


def parity():
    basis_errors = sum(advance(clmul(1 << i, k), 64) != advance(1 << i, n * 8)
                       for k, n in zip(K, (768, 512, 256)) for i in range(32))
    buf = bytearray()
    seed = 55
    for _ in range(3 * 1024 + 64):
        seed = (seed * 1664525 + 1013904223) & MASK
        buf.append(seed >> 24)
    digest = hashlib.sha256()
    cases = errors = 0
    for offset in range(64):
        data = memoryview(buf)[offset:]
        # Cache the complete groups shared by all prefixes. Each partial
        # group extends the previous prefix by one serial byte.
        state = MASK
        for n in range(2065):
            if n % 1024 == 0:
                if n:
                    state = group(state, data[n - 1024:n])
                tail = state
            else:
                tail = raw(tail, data[n - 1:n])
            want = binascii.crc32(data[:n])
            digest.update(want.to_bytes(4, "little"))
            errors += (tail ^ MASK) != want
            cases += 1
    for size in (BLOCK, SNAP, 128 * 1024 - 1, 128 * 1024 + 1):
        data = memoryview(bytes(buf) * (size // len(buf) + 2))[13:13 + size]
        state = MASK
        end = size - size % 1024
        for i in range(0, end, 1024):
            state = group(state, data[i:i + 1024])
        errors += (raw(state, data[end:]) ^ MASK) != binascii.crc32(data)
        cases += 1
    return dict(crc_cases=cases, crc_errors=errors, basis_errors=basis_errors,
                corpus_match=int(digest.hexdigest() ==
                                 "bf98288f1bca5ab3516b9990beddd8301ce77fd10ff20a64b0b3ac404615deea"),
                k768=K[0], k512=K[1], k256=K[2])


def envelope():
    # Assume exactly one snapshot scan exposed on the control path.
    # Decimal GB/s equals bytes/ns. Reject inconsistent disk floors.
    cases = errors = wins = switches = blocked = 0
    for blocks, slow, fast, disk, tax in itertools.product(
            BASE, (2, 3, 4), (4, 6, 8, 12, 16, 20, 24), (3, 4, 5, 6, 7, 8), (0, 50_000, 250_000)):
        before = BASE[blocks]
        peer = Fraction(blocks * BLOCK + SNAP, disk)
        if peer > before:
            continue
        a, b = Fraction(SNAP, slow), Fraction(SNAP, fast)
        rest = before - a
        after = max(rest + b, peer) + tax
        limit = Fraction(19 * before, 20)
        gate = after <= limit
        errors += gate != (rest + b + tax <= limit and peer + tax <= limit)
        errors += before - after > a - b - tax
        cases += 1
        wins += gate
        switches += peer > rest + b
        blocked += peer + tax > limit
    return dict(scenarios=cases, deadline_errors=errors, gate_passes=wins,
                switches=switches, floor_vetoes=blocked)


def bench(path, prefix):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    gains = {}
    for row in rows:
        key = row["kind"], int(row["blocks"]), int(row["round"])
        a, b = int(row["off_ns"]), int(row["on_ns"])
        if key in gains or min(a, b) <= 0:
            raise ValueError(row)
        gains[key] = Fraction(a - b, a)
    results = {}
    for kind, sizes in (("scan", [0]), ("write", [22, 32]), ("restore", BASE)):
        for size in sizes:
            group_gains = [gains.pop((kind, size, r)) for r in range(10)]
            results[f"{prefix}{kind}_{size}_ppm"] = round(median(group_gains) * 1_000_000)
    if gains:
        raise ValueError("unexpected samples")
    return results


if __name__ == "__main__":
    samples = (bench("paired.csv", "") | bench("repeat.csv", "repeat_")
               | bench("verified.csv", "verified_"))
    print(json.dumps({"metrics": parity() | envelope() | samples}))
