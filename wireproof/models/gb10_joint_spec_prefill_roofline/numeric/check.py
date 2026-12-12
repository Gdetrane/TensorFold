"""Deterministic rational checks independent of the Lean proof tactics."""
import json
from fractions import Fraction
from itertools import product


def select(linear, uniform, pooled):
    if pooled > max(linear, uniform):
        return "pooled", pooled
    if uniform > linear:
        return "uniform", uniform
    return "linear", linear


# r40 live_ab/*_ms.json, temp 0.7, aggregate in hundredths of a token/s.
# No S=3 receipt. Do not interpolate a control for that case.
receipts = [(7505, 8035, 7726), (8656, 9402, 9043), (12691, 11516, 12489)]
wins = [select(*rates)[0] for rates in receipts]
failures = cases = 0
for s, delta in product(range(1, 5), (1, 202, 313, 1023)):
    for k in range(16 - s):
        cost = 3434 + (s + k - 1) * delta
        for hits in range(k + 1):
            expected = s + hits
            threshold = Fraction(expected * delta, cost)
            for gain in (0, threshold - Fraction(1, 2**35), threshold,
                         threshold + Fraction(1, 2**35), 1):
                old = Fraction(expected, cost)
                new = Fraction(expected + gain, cost + delta)
                failures += (gain * cost > expected * delta) != (new > old)
                for linear, uniform in product((old, new), repeat=2):
                    arm, rate = select(linear, uniform, new)
                    failures += rate < max(linear, uniform, new)
                    failures += (arm == "linear") != (linear >= max(uniform, new))
                    cases += 1

errors = 0
for n in (1024, 1025, 1151, 2048, 4095, 4096, 8192):
    a = (n // 2 // 128) * 128
    ga = [None] * (2 * n)
    for begin, end in ((0, a), (a, n)):
        for rank, i in product(range(2), range(begin, end)):
            j = rank * n + i
            errors += ga[j] is not None
            ga[j] = (rank, i)
    errors += ga != list(product(range(2), range(n)))

residual = max(abs(37 * (x + y - max(x, y)) - 37 * min(x, y))
               for x, y in product((0, 1, 127, 4096, 10**9), repeat=2))
# GB10 verify curves in 10 us. One DSpark pass plus the r39 tree overhead
# per round, independent of the number of roots. Endpoint secants are the
# affine approximation. Raw adjacent costs include negative increments.
curves = (
    (2280, 2523, 2770, 3116, 3321, 3617, 3750, 3887, 4296, 4987, 4913, 5263, 5506, 5988, 6185, 6400),
    (2900, 3327, 3756, 4241, 4365, 4692, 5140, 5589, 5775, 6148, 6535, 6522, 7040, 7170, 7541, 7808),
)
prices = [(c[0] + 350 + 70, round(Fraction(c[-1] - c[0], 15))) for c in curves]
assert prices == [(2700, 275), (3320, 327)]
assert Fraction(12593, 12057) > Fraction(10444, 10000)
scale = 2**35
depth_cases = depth_errors = crossings = 0
for s in range(1, 5):
    for rows in range(s, 16):
        for e in (s * scale, rows * scale - 1 if rows > s else s * scale, rows * scale):
            thresholds = [Fraction(e * d, b + (rows - 1) * d)
                          for b, d in prices + [(3434, 313)]]
            depth_errors += not thresholds[2] < thresholds[1] < thresholds[0]
            for t, off in product(thresholds, (-1, 0, 1)):
                g = max(0, min(scale, int(t) + off))
                decisions = []
                for b, d in prices + [(3434, 313)]:
                    c = b + (rows - 1) * d
                    take = g * c > e * d
                    depth_errors += take != (Fraction(e + g, c + d) > Fraction(e, c))
                    decisions.append(take)
                depth_errors += decisions != sorted(decisions)
                crossings += decisions[1] and not decisions[0]
                depth_cases += 1
# The price domain covers all legacy deltas. A score below 2^-12 cannot win.
assert 3434 + 15 < 4096 and 16 * scale * 1023 < 2**64 and scale * (3434 + 15 * 1023) < 2**64
assert 0 < crossings < depth_cases
print(json.dumps({"metrics": {"cases": cases, "policy_errors": failures,
                              "receipt_errors": int(wins != ["uniform", "uniform", "linear"]),
                              "layout_errors": errors, "overlap_residual": residual,
                              "depth_cases": depth_cases, "depth_errors": depth_errors,
                              "strict_crossings": crossings}}))
