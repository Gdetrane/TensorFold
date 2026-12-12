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
print(json.dumps({"metrics": {"cases": cases, "policy_errors": failures,
                              "receipt_errors": int(wins != ["uniform", "uniform", "linear"]),
                              "layout_errors": errors, "overlap_residual": residual}}))
