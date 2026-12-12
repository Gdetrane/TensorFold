"""Reprice the frozen held-out transitions and check the integer selector."""

import json
from itertools import product
from pathlib import Path

# r38 verify ticks plus the r39 3.5 ms draft and 0.7 ms tree charge.
ticks = (
    2900,
    3327,
    3756,
    4241,
    4365,
    4692,
    5140,
    5589,
    5775,
    6148,
    6535,
    6522,
    7040,
    7170,
    7541,
    7808,
)
data = json.loads(Path("heldout.json").read_text())
metrics = {}
worst = []
screen = []
for streams, temp in product((1, 2), (0.7, 1.0)):
    for arm in ("1/1", "1/0", "0/1"):
        rows = data[f"{streams}/{temp}/{arm}"]
        batches = before = after = old = new = loss = 0
        for r, s, count, c, n, l in rows:
            assert streams <= r <= min(9 * streams, 16) and streams <= s <= min(
                9 * streams, 16
            )
            assert (
                streams * count <= c <= r * count and streams * count <= n <= s * count
            )
            assert 0 <= l <= r * count - c
            batches += count
            before += (ticks[r - 1] + 420) * count
            after += (ticks[s - 1] + 420) * count
            old += c
            new += n
            loss += l
        assert batches == 281 * 32
        pct = 100 * (new * before / (old * after) - 1)
        if arm == "1/1":
            # x <= y + loss for any shared continuation. Charge 100 us
            # extra per round to the new policy in the dominance check.
            charged = after + 10 * batches
            assert new <= old + loss and charged <= before
            worst.append(100 * (new * before / ((old + loss) * charged) - 1))
            if temp == 1.0:
                screen.append(pct)
        metrics[f"s{streams}_t{int(temp * 10)}_{arm.replace('/', '')}_pct"] = pct

# Compare the strict prefix scan with exact cross products, including
# nonmonotone costs and a first losing step followed by a better prefix.
cases = recoveries = 0
for roots, rate in ((1, 70), (2, 105)):
    for u in range(15, 101):
        for v in range(15, u + 1):
            values = [roots * 100]
            for j in range(min(9 * roots, 16) - roots):
                values.append(values[-1] + (u if j < 2 else v))
            q35 = [(x * (1 << 35) + 50) // 100 for x in values]
            scores = [
                p * 100000 - (rate * ticks[roots + i - 1] << 35)
                for i, p in enumerate(q35)
            ]
            exact = [
                x * 1000 - rate * ticks[roots + i - 1] for i, x in enumerate(values)
            ]
            best = max(range(len(scores)), key=scores.__getitem__)
            assert exact[best] == max(exact)
            assert max(map(abs, scores)) < 1 << 63
            recoveries += any(
                exact[j] < exact[j - 1] and exact[j - 1] < exact[best]
                for j in range(1, best)
            )
            cases += 1
metrics.update(
    batches=batches * 4,
    worst_charged_pct=min(worst),
    temp1_min_pct=min(screen),
    scans=cases,
    recoveries=recoveries,
)
print(json.dumps({"metrics": metrics}))
