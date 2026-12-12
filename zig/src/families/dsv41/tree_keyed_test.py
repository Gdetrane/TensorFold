"""Differential TP2 tests for the keyed frontier, including captured graph replay."""

import argparse
import ctypes
import json
import math
import random
import struct
from pathlib import Path

import torch
from tree_cuda_test import Driver, PackedOut
from tree_keyed_replay import choose, frames, keyed, read, tree


def synthetic(i):
    rng = random.Random(54000 + i)
    root = 42 + i
    layers = []
    parents = [root]
    for d in range(5):
        layer = {}
        for prev in parents:
            spread = (0.25, 2, 6, 12, 24)[(i + d) % 5]
            logits = sorted(
                [(rng.random() * spread, j) for j in rng.sample(range(129280), 12)],
                reverse=True,
            )
            z = math.log(sum(math.exp(x) for x, j in logits))
            layer[prev] = [(j, x - z) for x, j in logits[:4]]
        layers.append(layer)
        parents = sorted({token for row in layer.values() for token, _ in row})
    return 1024 + i * 17, root, layers, []


def pack(row):
    # Reconstitute two sufficient statistics with the exact total residual
    # mass on rank zero. No fifth token from either rank can enter the merge.
    tail = max(0, 1 - sum(math.exp(v) for i, v in row))
    for rank in (0, 1):
        local = [(i, v) for i, v in row if i // 64640 == rank]
        mass = sum(math.exp(v) for i, v in local) + (0 if rank else tail)
        ids, vals = zip(*(local + [(0xFFFFFFFF, -math.inf)] * (4 - len(local))))
        yield struct.pack("<4f4I2f2I", *vals, *ids, 0.0, mass, 0, 0)


class Shards:
    """Run the production tile and rank reductions for both TP2 halves on one GPU."""

    def __init__(self, capture, shard):
        self.root = capture / "val"
        self.files = json.loads((self.root / "manifest.json").read_text())["frames"]
        head, embed = read(
            shard, ["mtp.2.markov_head." + s + ".weight" for s in ("head", "embed")]
        )
        self.head = head.half().cuda()
        self.embed = embed.half().cuda()
        self.slots = torch.full((len(embed),), -1, device="cuda", dtype=torch.int32)

    def batch(self, indices):
        bases = torch.stack(
            [read(self.root / self.files[i]["file"], ["base"])[0] for i in indices]
        ).cuda()
        self.base = [a.contiguous() for a in bases.chunk(2, dim=-1)]

    def reduce(self, driver, level, work, w):
        cols = self.head.shape[0] // 2
        tiles = (cols + 255) // 256
        partial = torch.empty((w, tiles, 12), dtype=torch.int32, device="cuda")
        out = torch.empty((2, w, 12), dtype=torch.int32, device="cuda")
        prev = work[: 2 * w].view(torch.int64)
        bias = self.embed[prev] @ self.head.T
        for r, stage in enumerate(bias.chunk(2, dim=-1)):
            driver.run(
                "markov_tiles_batch",
                (tiles, w, 1),
                (256, 1, 1),
                self.base[r],
                stage.contiguous(),
                stage,
                self.slots,
                work,
                level,
                5,
                0,
                cols,
                r * cols,
                partial,
                tiles,
            )
            driver.run(
                "markov_rank_batch",
                (1, w, 1),
                (256, 1, 1),
                partial,
                work,
                0,
                tiles,
                out[r],
            )
        return out


def exercise(driver, batch, seed, active, steps, graph_cases, shards=None):
    n = len(batch)
    ts = steps + 1
    temps = [0.7 if (seed + k) % 2 else 1.0 for k in range(n)]
    keys = [(seed + k) | (1 << 62) for k in range(n)]
    limits = [steps, max(1, steps - 1) if seed % 3 == 0 else steps]
    params = bytearray(n * ts * 8)
    refs = []
    primary = []
    for k, (q, root, layers, tg) in enumerate(batch):
        struct.pack_into("<qq", params, k * ts * 8, root, limits[k])
        params.extend(
            struct.pack(
                "<QQfIff", keys[k], q + 1, temps[k] if active else 0.0, 20, 0.95, 0.0
            )
        )
        chain = [root]
        for layer in layers[:steps]:
            chain.append(layer[chain[-1]][0][0])
        primary.extend(chain)
        refs.append(tree((q, root, layers[: limits[k]], tg), keys[k], temps[k], active))
    expected, rows = choose(refs, active)
    inputs = torch.frombuffer(params, dtype=torch.uint8).cuda()
    draft = torch.empty_like(inputs)
    work = torch.empty(2800, dtype=torch.int32, device="cuda")
    output = torch.zeros(n * 216, dtype=torch.uint8, device="cuda")
    driver.run("mvt_init", (n, 1, 1), (32, 1, 1), inputs, work, ts, 14, 9)
    draft.copy_(inputs)
    stats = []
    for level in range(steps):
        w = n if not level else min(16, 9 * n)
        if shards is not None:
            gpu = shards.reduce(driver, level, work, w)
        else:
            words = work.cpu()
            ranks = bytearray(w * 96)
            for j, (s, prev) in enumerate(
                zip(
                    words[32 : 32 + w].tolist(),
                    words[: 2 * w].view(torch.int64).tolist(),
                )
            ):
                if s < 0:
                    continue
                for rk, record in enumerate(pack(batch[s][2][level][prev])):
                    at = (rk * w + j) * 48
                    ranks[at : at + 48] = record
            gpu = torch.frombuffer(ranks, dtype=torch.uint8).cuda()
        args = (level, ts, n, w, 0.15, 8, 3, 14, 313, int(level + 1 == steps))
        stats.append((gpu, args))
        driver.run(
            "mvt_keyed_step", (1, 1, 1), (32, 1, 1), gpu, work, draft, output, *args
        )
    assert draft.view(torch.int64)[: n * ts].tolist() == primary
    raw = output.cpu().numpy().tobytes()
    for k, (q, root, layers, tg) in enumerate(batch):
        t = PackedOut.from_buffer_copy(raw, k * ctypes.sizeof(PackedOut))
        assert t.tokens[0] == root and t.len == len(expected[k]), (
            seed,
            steps,
            k,
            t.len,
            expected[k],
        )
        paths = [()]
        for j in range(1, t.len):
            parent = t.parents[j]
            assert 0 <= parent < j and t.mask[j] == (t.mask[parent] | (1 << j))
            path = paths[parent] + (t.tokens[j],)
            d = len(path) - 1
            assert d + 1 == t.depths[j] <= limits[k]
            row = layers[d][t.tokens[parent]]
            assert row[t.ranks[j]][0] == t.tokens[j]
            probs = (
                keyed(row, keys[k], q + d + 1, temps[k], d)
                if active
                else [(i, math.exp(z)) for i, z in row]
            )
            assert abs(dict(probs)[t.tokens[j]] - t.p_draft[j]) < 2e-5, (
                seed,
                k,
                j,
                d,
                row,
                probs,
                t.p_draft[j],
            )
            paths.append(path)
        assert set(paths) == expected[k], (seed, steps, k, paths, expected[k])
    if not active:
        draft.copy_(inputs)
        output.zero_()
        driver.run("mvt_init", (n, 1, 1), (32, 1, 1), draft, work, ts, 14, 9)
        for gpu, args in stats:
            driver.run(
                "mvt_step", (1, 1, 1), (32, 1, 1), gpu, work, draft, output, *args
            )
        assert output.cpu().numpy().tobytes() == raw
    if graph_cases is not None:
        graph_cases.append((inputs, stats, raw))
    return rows


def replay_graph(driver, cases, n, steps):
    inputs = torch.empty_like(cases[0][0])
    draft = torch.empty_like(inputs)
    work = torch.empty(2800, dtype=torch.int32, device="cuda")
    output = torch.empty(n * 216, dtype=torch.uint8, device="cuda")
    staged = [(torch.empty_like(gpu), args) for gpu, args in cases[0][1]]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output.zero_()
        draft.copy_(inputs)
        driver.run("mvt_init", (n, 1, 1), (32, 1, 1), draft, work, steps + 1, 14, 9)
        for gpu, args in staged:
            driver.run(
                "mvt_keyed_step", (1, 1, 1), (32, 1, 1), gpu, work, draft, output, *args
            )
    for data, stats, raw in cases + cases[::-1]:
        inputs.copy_(data)
        for (dst, _), (src, _) in zip(staged, stats):
            dst.copy_(src)
        graph.replay()
        assert output.cpu().numpy().tobytes() == raw


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cubin", type=Path)
    ap.add_argument("--capture", type=Path)
    ap.add_argument("--shard", type=Path)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    driver = Driver(args.cubin)
    count = graphs = rows = 0
    for n in (1, 2):
        for steps in range(1, 6):
            cases = []
            for j in range(4 if args.quick else 48):
                batch = [synthetic(j * 2 + k) for k in range(n)]
                rows += exercise(driver, batch, j, j % 3 != 1, steps, cases)
                count += n
            replay_graph(driver, cases, n, steps)
            graphs += 2 * len(cases)
    print(f"{count} synthetic trees, {rows} rows, {graphs} graph launches")
    if args.capture:
        data = list(frames(args.capture, args.shard, "val"))
        shards = Shards(args.capture, args.shard)
        count = rows = 0
        for n in (1, 2):
            for i in range(4 if args.quick else len(data)):
                indices = [(i + len(data) * k // n) % len(data) for k in range(n)]
                shards.batch(indices)
                rows += exercise(
                    driver, [data[j] for j in indices], i, True, 5, None, shards
                )
                count += n
        print(f"{count} captured trees, {rows} rows")
