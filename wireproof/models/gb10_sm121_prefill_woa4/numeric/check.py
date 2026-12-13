"""Enumerate the admitted grid, workspace and model gates with integer units."""
import itertools
import json

metrics = {}
pitch = 384 * (4096 + 4)
blocks = 0
for m in range(256, 385):
    tiles = (m + 127) // 128
    # Compare the actual V4 pid mapping (group=NB=8) with logical view tiles.
    footprints = set()
    for g, pid in itertools.product(range(4), range(8 * tiles)):
        first = pid // 64 * 8
        rows = min(tiles - first, 8)
        m0 = (first + pid % 64 % rows) * 128
        pn = pid % 64 // rows
        footprints.add((g, m0, min(m0 + 128, m), g * 1024 + pn * 128))
    assert footprints == {
        (g, r, min(r + 128, m), col)
        for g in range(4)
        for r in range(0, m, 128)
        for col in range(g * 1024, (g + 1) * 1024, 128)
    }
    assert len(footprints) == 32 * tiles <= 96
    blocks += len(footprints)
    assert sum((end - start) * 128 for _, start, end, _ in footprints) == 4096 * m
    for g in range(4):
        scales = g * pitch + ((4096 * m + 255) & ~255)
        assert scales % 256 == 0
        assert scales + 4 * m <= (g + 1) * pitch <= 2 * 4096 * 1024
metrics.update(grid_blocks=blocks, scratch_end=4 * pitch, heights=129)
for tile in (64, 96, 128):
    metrics[f"pad_{tile}"] = ((352 + tile - 1) // tile) * tile - 352

# Synthetic microseconds. Include wins, losses, ties and both gap anchors.
passed = ties = cases = insufficient = 0
for a, b, c, d, launch, tax in itertools.product(
    (10, 30), (40, 100, 500), (30, 40, 120), range(40, 2100, 10), (0, 5), (0, 10)
):
    serial = 4 * (a + b + 2 * launch)
    batched = c + d + 2 * launch + tax
    win = 10 * batched <= 9 * serial
    assert win == (10 * d <= 36 * (a + b) + 52 * launch - 10 * (c + tax))
    ties += 10 * batched == 9 * serial
    passed += win
    for before, n, jitter in itertools.product((255000, 331300), (20, 40), (0, 1000)):
        rest = before - n * serial
        assert rest >= 0
        after = rest + n * batched + jitter
        assert (after < 220000) == (before - 220000 + jitter < n * (serial - batched))
        insufficient += win and after >= 220000
        cases += 1
metrics.update(gap_cases=cases, stage_passes=passed, stage_ties=ties,
               stage_pass_but_gap_miss=insufficient)
print(json.dumps({"metrics": metrics}))
