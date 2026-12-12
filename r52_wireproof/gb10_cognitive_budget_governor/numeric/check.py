"""Check the discrete policy against rational bounds and frozen r51 aggregates."""
import json
from fractions import Fraction
from itertools import product
from math import ceil


def reserve(b, m, bps):
    return min(b - 1, max(m, (b * bps + 9999) // 10000))


def select(cut, t, h, threshold):
    return t > cut or h >= threshold


# Each maximum is over successful natural closes, inclusive of the end marker.
# All capped examples have reasoning_tokens == completion_tokens == b.
# Suite, B, passes, last pass, caps, cap wall ms, total wall ms.
suites = [
    ("aime", 16384, 56, 11362, 4, 2070292, 8407166),
    ("gpqa", 12288, 158, 10785, 30, 12140882, 27177626),
]
metrics = {}
for suite, b, passes, last, caps, wall, total in suites:
    cut = b - reserve(b, 512, 1000)
    metrics[suite + "_caps"] = caps * select(cut, b + 1, 0, 1)
    metrics[suite + "_passes_protected"] = passes * (not select(cut, last, 0, 1))
    metrics[suite + "_margin"] = cut - last
    metrics[suite + "_cap_wall_share"] = wall / total

errors = cases = 0
for b, m, rate in product([2, 1024, 5120, 5121, 12288, 16384, 2**32 - 1],
                          [1, 512, 2**32 - 1], [0, 1, 1000, 9999, 10000]):
    r = reserve(b, m, rate)
    cut = b - r
    oracle = min(b - 1, max(m, ceil(Fraction(rate, 10000) * b)))
    errors += int(r != oracle or not (0 < cut < b))
    for delta, h in product([-1, 0, 1], [49, 50, 51]):
        cases += 1
        errors += int(select(cut, cut + delta, h, 50) != (delta > 0 or h >= 50))
metrics.update(cases=cases, errors=errors)

# Stress the assumptions separately. A stalled stratum with zero rescue
# or an answer that fills the reserve cannot support strict dominance.
strict = 0
for p, rescue, cost in product([Fraction(4, 60), Fraction(30, 198)],
                               [0, Fraction(1, 4), 1], [0, 511, 512, 513]):
    gain = p * rescue
    latency = p * (cost - 512)
    strict += int(gain > 0 and latency < 0)
metrics["strict_scenarios"] = strict
metrics["one_lost_pass_net"] = float(4 * Fraction(1, 8) - 1)
print(json.dumps({"metrics": metrics}))
