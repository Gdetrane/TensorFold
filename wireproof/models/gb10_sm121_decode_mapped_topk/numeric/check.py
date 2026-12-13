"""Exact workload totals. All service times in microseconds, never sm_75 timings."""

import json
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

cells = json.loads(Path(__file__).with_name("cells.json").read_text())
row = 129280 * 4
record = 8 * 64 + 8
scan_bytes = row + 2 * 1024 * 8 + 20 * 128 * 4 + record
bw = 273000
sms, clock_mhz = 48, 2184
peak_ctas = min(1536 // 256, 65536 // (256 * 15))
capacity = sms * peak_ctas
waves = (16 * 128 + capacity - 1) // capacity
footprint = 16 * (row + 8192 + record)
assert footprint < 24 * 2**20
assert Q(18 * 2**20, bw) < 70
gates = wins = losses = 0
metrics = {
    "peak_waves_at_16": waves,
    "collect_sms_at_16": min(16, sms),
    "footprint_bytes": footprint,
    "residual_cycles": 40 * clock_mhz,
}
for cell, (n, r, p, wall) in cells.items():
    assert n == 8992 and n <= p <= r <= 16 * n
    for scan, tax, fallback in product(
        (10, 25, 50, 100, 200), (10, 40, 100, 300), (0, 10, 50, 100)
    ):
        f = Q(fallback, 100)
        dense = Q(2 * r * row, bw) + p * scan
        attempt = Q(r * scan_bytes, bw) + n * tax
        small = 2 * p
        draw = 3 * p
        mapped = attempt + (1 - f) * small + f * dense
        delta = dense - mapped
        assert delta == (1 - f) * (dense - small) - attempt
        hit = 20 * (mapped + draw) <= 19 * (dense + draw)
        assert hit == (20 * (attempt + (1 - f) * small) + draw <= (19 - 20 * f) * dense)
        assert (51 * delta >= wall) == (Q(wall, wall - delta) >= Q(51, 50))
        gates += 1
        wins += hit
        losses += delta < 0
        if (scan, tax, fallback) == (100, 40, 10):
            name = cell.replace("/", "_").replace(".", "")
            metrics[name + "_readout_pct"] = float(100 * delta / (dense + draw))
            metrics[name + "_decode_pct"] = float(100 * delta / (wall - delta))
            metrics[name + "_saved_us"] = float(delta / n)
            metrics[name + "_max_tax_us"] = float(
                (delta + tax * n - (dense + draw) / 20) / n
            )

# Exhaust all tie patterns in a small analogue, including overflow and an uneven tail.
checks = overflows = 0
for logits in product(range(3), repeat=9):
    keys = [(x, -i) for i, x in enumerate(logits)]
    groups = [keys[i : i + 2] for i in range(0, len(keys), 2)]
    winners = sorted(groups, key=max, reverse=True)[:3]
    pivot = max(winners[-1])
    keep = [x for g in winners for x in g if x >= pivot]
    assert len(keep) >= 3
    assert sorted(keep, reverse=True)[:3] == sorted(keys, reverse=True)[:3]
    overflows += len(keep) > 4
    checks += 1
metrics.update(
    gates=gates, wins=wins, losses=losses, checks=checks, overflows=overflows
)
print(json.dumps({"metrics": metrics}, indent=2))
