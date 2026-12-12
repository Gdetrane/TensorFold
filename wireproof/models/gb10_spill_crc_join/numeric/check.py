"""Audit IEEE slicing, historical payloads and the competing-path deadline."""
import binascii
import csv
import json
from fractions import Fraction
from itertools import product
from random import Random
from statistics import median

with open("fixture.json", encoding="utf-8") as src:
    fixture = json.load(src)


def advance(x):
    for _ in range(8):
        x = (x >> 1) ^ (0xEDB88320 if x & 1 else 0)
    return x


table = [list(range(256))]
for _ in range(8):
    table.append([advance(x) for x in table[-1]])


def sliced(data, initial):
    state = initial ^ 0xFFFFFFFF
    n = len(data) // 8 * 8
    for i in range(0, n, 8):
        word = int.from_bytes(data[i:i + 8], "little") ^ state
        state = 0
        for j in range(8):
            state ^= table[8 - j][(word >> (8 * j)) & 255]
    for b in data[n:]:
        state = (state >> 8) ^ table[1][(state ^ b) & 255]
    return state ^ 0xFFFFFFFF


rng = Random(5401)
cases = [(bytes([b]) + bytes(n), 0xFFFFFFFF) for b in range(256) for n in range(8)]
cases += [(rng.randbytes(n), rng.getrandbits(32)) for n in range(1025)]
cases += [(rng.randbytes(4096 + n), 0) for n in range(8)]
errors = sum(sliced(b, seed) != binascii.crc32(b, seed) for b, seed in cases)
s = fixture["snapshot_bytes"]
block = fixture["block_tokens"] * fixture["token_bytes"]
peak = fixture["peak_tokens"] * fixture["token_bytes"]
bulk = fixture["restored_tokens"] * fixture["token_bytes"]
fixed = s * fixture["restores"]
metrics = dict(crc_cases=len(cases), crc_errors=errors, old_bytes=bulk + 2 * fixed,
               new_bytes=bulk + fixed, peak_snapshot_only_ppm=round(1e6 * s / (peak + 2*s)))

# Each row contains an O_DIRECT store restore and one separately timed scalar scan.
# The critical path is at least two snapshot scans, or total CRC work / four
# workers, whichever is larger, at constant cost per byte. Use the fastest scan
# in the fixture as a conservative local rate proxy, not a GB10 prediction.
scan_ns = min(crc for pairs in fixture["host_samples"].values() for _, crc in pairs)
shares = []
for k, pairs in fixture["host_samples"].items():
    restore = median(t for t, _ in pairs)
    shares.append(max(8*s, int(k)*block + 2*s) * scan_ns / (4*s*restore))
metrics["min_proxy_crc_ppm"] = round(1e6 * min(shares))

# Exact integer ticks. Exercise changes of critical path, no benefit under
# disk saturation, and both sides of the five percent boundary including ties.
trials = violations = wins = switches = ties = 0
for blocks, snaps, slow, fast, rest, peer, saved, tax in product(
        (0, 1, 4, 22, 32, peak // block), (0, 1), (2, 8), (1, 2),
        (0, 20, 200), (0, 20, 200, 2000), (0, 1, 10), (0, 1, 20)):
    b = blocks * block // 8192
    a = snaps * s // 8192
    old = (b + 2*a) * slow
    new = (b + a) * fast
    other = max(0, peer - saved)
    before = max(old + rest, peer)
    after = max(new + rest, other) + tax
    d = min(old - new, peer - other)
    win = 20 * after <= 19 * before
    test = 20 * (new + rest + tax) <= 19 * before and 20 * (other + tax) <= 19 * before
    violations += (old - new != a * slow + (b + a) * (slow - fast)
                   or d < 0 or after + d > before + tax or win != test
                   or (b > 18*a and slow == fast and 20*(new+rest) <= 19*(old+rest)))
    trials += 1
    wins += int(win and before > 0)
    switches += int((old + rest - peer) * (new + rest - other) < 0)
    ties += int(before > 0 and 20 * after == 19 * before)
metrics.update(paths=trials, path_errors=violations, gate_passes=wins, rank_swaps=switches,
               boundary_ties=ties)

# Paired alternating arms, one warmup after each reopen. The final two
# columns are an independent strip-back experiment with slicing always on.
with open("paired.csv", newline="", encoding="utf-8") as src:
    rows = [tuple(map(int, row)) for row in list(csv.reader(src))[1:]]
sizes = (4, 22, 32, 44, 164)
if sorted(r[:2] for r in rows) != list(product(sizes, range(10))):
    raise ValueError("incomplete or duplicated restore pairs")
if min(min(r[2:]) for r in rows) <= 0:
    raise ValueError("invalid restore time")
gains = {k: [1 - Fraction(on, off) for b, _, off, on, _, _ in rows if b == k] for k in sizes}
metrics.update(
    measured_pairs=len(rows),
    local_wins=sum(on < off for _, _, off, on, _, _ in rows),
    local_min_median_ppm=round(10**6 * min(map(median, gains.values()))),
    short_reuse_ppm=round(10**6 * median(
        1 - Fraction(one, two) for b, _, _, _, two, one in rows if b == 4)),
)
print(json.dumps({"metrics": metrics}))
