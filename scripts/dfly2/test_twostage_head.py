"""Run the stdlib packing tests, or sweep the frozen states using CPU PyTorch.

For the serving oracle, put the experiment's tools/dsv41_weights.py on
PYTHONPATH. Pass --sweep --gold-dir DIR --out SHARDS to reconstruct the
EXL3 reference and pack the qualifying head. Reuse reference files with
--exl-logits DIR/exl.f32 --rescore-head DIR/exl-decoded.safetensors.
"""

import argparse
import hashlib
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pack_twostage_head as packer
from inspect_checkpoint import shard_entries

CASES = ("B1_L47", "B1_L2113", "B2_L300", "B4_L47", "B4_L2113")
FIXTURES = Path(
    "/home/giorgio/.gemini/antigravity-cli/brain/61570494-2c4c-473f-9ec5-f410d33ecbaf/scratch/dfly2/fixtures/dfly2_e2e_fixture"
)
BLOCKS, KEEP = 64, 2


def source(path, rows, width):
    import torch

    e = shard_entries(path, validate=False)["head.weight"]
    if (e.dtype, e.shape, e.size) != ("BF16", (rows, width), 2 * rows * width):
        raise ValueError("invalid source")
    raw = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)
    return raw[e.offset : e.offset + e.size].view(torch.bfloat16).reshape(e.shape)


def states(root):
    import torch

    def read(directory, spec, dtype):
        data = (directory / spec["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError(f"fixture mismatch: {spec['file']}")
        return torch.frombuffer(bytearray(data), dtype=dtype).reshape(spec["shape"])

    xs, ids = [], []
    for case in CASES:
        d = root / case
        specs = json.loads((d / "manifest.json").read_text())["tensors"]
        xs.append(
            torch.stack([read(d, specs[f"corr_step_{i}_out"], torch.bfloat16) for i in range(5)], 1).flatten(
                0, 1
            )
        )
        ids.append(read(d, specs["draft_tokens"], torch.int64).flatten())
    return torch.cat(xs), torch.cat(ids)


def prepare_exl(shard, directory, fixtures):
    """Adapt the project's D4 FP64 decoder (work/tools/dsv41_weights.py)."""
    import numpy as np
    import torch
    from dsv41_weights import exl3_dequantize

    entries = shard_entries(shard, validate=False)

    def view(key, dtype):
        e = entries["head." + key]
        return np.memmap(shard, dtype, "r", offset=e.offset, shape=e.shape)

    tr, su, sv = view("trellis", "<i2"), view("suh", "<f2"), view("svh", "<f2")
    vocab, width = 2 * packer.LOCAL, packer.HIDDEN
    if tr.shape != (width // 16, vocab // 16, 96) or "head.mul1" not in entries:
        raise ValueError("expected deployed six-bit mul1 head")
    x, _ = states(fixtures)
    x = x.double().numpy()
    logits = np.empty((len(x), vocab), dtype="<f4")
    header = json.dumps(
        {"head.weight": {"dtype": "BF16", "shape": [vocab, width], "data_offsets": [0, 2 * vocab * width]}}
    ).encode()
    header += b" " * (-len(header) % 8)
    directory.mkdir(parents=True, exist_ok=True)
    weights_path, logits_path = directory / "exl-decoded.safetensors", directory / "exl.f32"
    with weights_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header)) + header)
        for lo in range(0, vocab, 1024):
            hi = min(lo + 1024, vocab)
            w = exl3_dequantize(tr[:, lo // 16 : hi // 16], su, sv[lo:hi])
            logits[:, lo:hi] = x @ w
            torch.from_numpy(w.T.copy()).bfloat16().view(torch.uint16).numpy().tofile(f)
    logits.tofile(logits_path)
    return weights_path, logits_path


def decoded(w, bits):
    g = w.reshape(-1, packer.GROUP[bits])
    limit = (1 << bits) - 1
    peak = g.abs().amax(1, keepdim=True)
    scale = (peak * (0.7 if bits == 2 else 0.9) / limit).clamp_min(2**-24).half().double()
    scale[peak == 0] = 0
    # Count crossed midpoints directly, independent of the packer's BF16 lookup.
    q = g.sign().masked_fill(g == 0, 1)
    level = g.new_ones(g.shape)
    for threshold in range(2, limit, 2):
        level += 2 * (g.abs() >= scale * threshold)
    return (q * level * scale).reshape_as(w)


def w8(w):
    g = w.reshape(-1, 128)
    peak = g.abs().amax(1, keepdim=True)
    return (((g * 127) / peak.masked_fill(peak == 0, 1)).round() * (peak / 127).float()).reshape_as(w)


def project(x, head, alternate):
    import torch

    names = ["bf16", "w8", 2, 3] + (["serving-bf16", "serving-w8"] if alternate is not None else [])
    logits = {name: torch.empty((len(x), len(head)), dtype=torch.float32) for name in names}
    x = x.double()
    for lo in range(0, len(head), 512):
        sl = slice(lo, lo + 512)
        w = head[sl].double()
        for name, weights in (("bf16", w), ("w8", w8(w)), (2, decoded(w, 2)), (3, decoded(w, 3))):
            logits[name][:, sl] = (x @ weights.T).float()
        if alternate is not None:
            w = alternate[sl].double()
            for name, weights in (("serving-bf16", w), ("serving-w8", w8(w))):
                logits[name][:, sl] = (x @ weights.T).float()
    return logits


def shortlist(scores):
    """CUDA stripes groups of 16 rows across CTAs; ties favor the lowest ID."""
    import torch

    m, n = scores.shape
    width = math.ceil(n / (BLOCKS * 16)) * 16
    ids = torch.arange(BLOCKS * width).reshape(-1, BLOCKS, 16).transpose(0, 1).reshape(BLOCKS, width)
    padded = torch.nn.functional.pad(scores, (0, ids.numel() - n), value=-math.inf)[:, ids]
    local = padded.argsort(dim=-1, descending=True, stable=True)[:, :, :KEEP]
    pool = ids.expand(m, -1, -1).gather(2, local).flatten(1).sort().values
    order = scores.gather(1, pool).argsort(dim=1, descending=True, stable=True)
    return pool.gather(1, order)


def evaluate(approx, fine, candidates, k):
    import torch

    records = []
    all_ids = []
    for rank, (a, f, pool) in enumerate(zip(approx.chunk(2, 1), fine.chunk(2, 1), candidates)):
        ids = pool[:, :k].sort().values
        exact = f.gather(1, ids)
        maximum, index = exact.max(1)
        winner = ids.gather(1, index[:, None]).flatten() + rank * a.shape[1]
        merged = a.double().scatter_(1, ids, exact.double())
        records.append((maximum, winner, merged.logsumexp(1)))
        all_ids.append(ids + rank * a.shape[1])
    mx, win, lse = (torch.stack(field, 1) for field in zip(*records))
    maximum, rank = mx.max(1)
    winner = win.gather(1, rank[:, None]).flatten()
    p = (maximum - lse.logsumexp(1)).exp()
    return torch.cat(all_ids, 1), winner, p, records


def sweep(args, work):
    import torch

    torch.set_num_threads(4)
    if not args.exl_logits and not args.exl_shard:
        args.exl_shard = (
            packer.RELEASE.parents[1] / "deepseek-v41-flash-1017-exl3-eaq/model-00038-of-00039.safetensors"
        )
    if args.exl_shard:
        if args.exl_logits or args.rescore_head:
            raise ValueError("--exl-shard creates both reference files")
        args.rescore_head, args.exl_logits = prepare_exl(args.exl_shard, args.gold_dir or work, args.fixtures)
    x, fixture_ids = states(args.fixtures)
    vocab, width = 2 * packer.LOCAL, packer.HIDDEN
    head = source(args.head, vocab, width)
    alt = source(args.rescore_head, vocab, width) if args.rescore_head else None
    scores = project(x, head, alt)
    if not torch.equal(scores["bf16"].bfloat16().float().argmax(1), fixture_ids):
        raise ValueError("release BF16 oracle differs from stored tokens")
    if args.exl_logits.stat().st_size != len(x) * vocab * 4:
        raise ValueError("EXL3 reference has the wrong size")
    gold = torch.from_file(str(args.exl_logits), size=len(x) * vocab).view(len(x), vocab)
    if not gold.isfinite().all():
        raise ValueError("invalid EXL3 reference")
    goldmax, goldid = gold.max(1)
    goldp = (goldmax - gold.double().logsumexp(1)).exp()
    print("oracle", "EXL3 (FP64 CPU reconstruction)", "states", len(x), flush=True)
    print("bits K stage2 fullK_recall CTA_recall top1 p1_MAE", flush=True)
    options = []
    for bits in (2, 3):
        ranks = scores[bits].chunk(2, 1)
        pools = [shortlist(a) for a in ranks]
        full = [
            a.argsort(dim=1, descending=True, stable=True)[:, :64] + r * packer.LOCAL
            for r, a in enumerate(ranks)
        ]
        for k in (16, 32, 64):
            recall = int((torch.cat([f[:, :k] for f in full], 1) == goldid[:, None]).any(1).sum())
            for name in ("w8", "bf16", "serving-w8", "serving-bf16"):
                if name not in scores:
                    continue
                ids, winner, p, records = evaluate(scores[bits], scores[name], pools, k)
                retained = int((ids == goldid[:, None]).any(1).sum())
                hits, mae = int((winner == goldid).sum()), float((p - goldp).abs().mean())
                print(bits, k, name, recall, retained, hits, f"{mae:.8f}", flush=True)
                if hits >= len(x) - 1 and mae < 0.015 and (bits != 2 or k >= 32):
                    options.append(
                        (bits, k, name.endswith("bf16"), name.startswith("serving"), name, records)
                    )
    if not options:
        raise SystemExit("No option meets the post-rescore gates")
    # At either scan width W8 fits the 0.5 GiB per-rank target. A BF16
    # rescore is the fallback when W8 misses the quality gates.
    bits, k, _, _, name, _ = min(options, key=lambda o: (o[0], o[2], o[1], o[3]))
    print(f"selected bits={bits} k={k} stage2={name}", flush=True)
    if args.gold_dir:
        args.gold_dir.mkdir(parents=True, exist_ok=True)
        x.view(torch.uint16).numpy().tofile(args.gold_dir / "hidden.bf16")
        for b, depth, _, _, mode, variant in options:
            for rank, fields in enumerate(variant):
                rows = zip(*[v.tolist() for v in fields])
                (args.gold_dir / f"b{b}-k{depth}-{mode}-r{rank}.gold").write_bytes(
                    b"".join(struct.pack("<fifI", a, i, z, 0) for a, i, z in rows)
                )
    if args.out:
        packer.pack(
            args.head,
            args.rescore_head if name.startswith("serving") else args.head,
            args.out,
            bits,
            k,
            name.split("-")[-1],
        )


class Packing(unittest.TestCase):
    def test_code_planes(self):
        for bits in (2, 3):
            vals = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 0.125] * 16
            raw = b"".join(struct.pack("<f", x)[2:] for x in vals)
            low, high, sc = packer.planes(raw, bits)
            limit = (1 << bits) - 1
            for i, x in enumerate(vals):
                idx = (low[i // 4] >> (2 * (i % 4))) & 3
                if bits == 3:
                    packet = struct.unpack_from("<H", low, 2 * (i // 8))[0] | high[i // 8] << 16
                    idx = (packet >> (3 * (i % 8))) & 7
                (s,) = struct.unpack_from("<e", sc, 2 * (i // packer.GROUP[bits]))
                got = (2 * idx - limit) * s
                self.assertAlmostEqual(abs(got - x), min(abs(j * s - x) for j in range(-limit, limit + 1, 2)))
        with self.assertRaises(ValueError):
            packer.planes(struct.pack("<H", 0x7FC0) * 64, 2)

    def test_rank_files(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            raw = struct.pack("<H", 0x3F80) * 128 + struct.pack("<H", 0xC000) * 128
            h = json.dumps(
                {"head.weight": {"dtype": "BF16", "shape": [2, 128], "data_offsets": [0, 512]}}
            ).encode()
            h += b" " * (-len(h) % 8)
            path = out / "source.st"
            path.write_bytes(struct.pack("<Q", len(h)) + h + raw)
            for bits in (2, 3):
                for mode in ("bf16", "w8"):
                    packer.pack(path, path, out, bits, 32, mode, 1, 128)
                    for rank in range(2):
                        e = shard_entries(out / f"head_rank{rank}.safetensors", validate=False)
                        self.assertEqual(
                            e["rescore"].read(),
                            raw[rank * 256 : (rank + 1) * 256]
                            if mode == "bf16"
                            else bytes([127 if rank == 0 else 129]) * 128,
                        )
                        self.assertEqual(e["low"].read(), bytes([255 if rank == 0 else 0]) * 32)
                        self.assertEqual("high" in e, bits == 3)

    def test_v2_shortlist_and_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            # 4 rows (2 per rank in source), distinct values per row
            vals = [0x3F80, 0x4000, 0xC000, 0xBF80]  # 1.0, 2.0, -2.0, -1.0
            raw = b"".join(struct.pack("<H", v) * 128 for v in vals)
            h = json.dumps(
                {"head.weight": {"dtype": "BF16", "shape": [4, 128], "data_offsets": [0, len(raw)]}}
            ).encode()
            h += b" " * (-len(h) % 8)
            path = out / "source.st"
            path.write_bytes(struct.pack("<Q", len(h)) + h + raw)

            # Pack a 2-token v2 shortlist in reverse preference order [3, 1] -> rank0 gets [3], rank1 gets [1]
            packer.pack(path, path, out, 2, 16, "w8", rows=2, width=128, token_ids=[3, 1], prefix="head_s32k")
            metas = []
            for rank, expected_id in enumerate((3, 1)):
                shard = out / f"head_s32k_rank{rank}.safetensors"
                with shard.open("rb") as f:
                    hlen = struct.unpack("<Q", f.read(8))[0]
                    meta = json.loads(f.read(hlen))["__metadata__"]
                metas.append(meta)
                self.assertEqual(meta["format"], "dfly2-twostage-v2")
                self.assertEqual(meta["rank"], str(rank))
                self.assertEqual(meta["k"], "16")
                e = shard_entries(shard, validate=False)
                self.assertEqual(e["token_ids"].dtype, "I32")
                self.assertEqual(e["token_ids"].shape, (1,))
                self.assertEqual(struct.unpack("<i", e["token_ids"].read()), (expected_id,))
                # Row 3 is -1.0 -> negative INT8 (-127 = 129 unsigned), row 1 is +2.0 -> +127
                self.assertEqual(e["rescore"].read(), bytes([129 if rank == 0 else 127]) * 128)
            self.assertEqual(metas[0]["pair_id"], metas[1]["pair_id"])

            # Validation guards
            with self.assertRaises(ValueError):
                packer.pack(path, path, out, 2, 16, "w8", rows=2, width=128, token_ids=[0, 1, 2])
            with self.assertRaises(ValueError):
                packer.pack(path, path, out, 2, 16, "w8", rows=2, width=128, token_ids=[1, 1])
            with self.assertRaises(ValueError):
                packer.pack(path, path, out, 2, 16, "w8", rows=2, width=128, token_ids=[0, 4])
            with self.assertRaises(ValueError):
                packer.pack(path, path, out, 2, 16, "w8", rows=2, width=128, prefix="../bad")

    def test_rank_vocab_and_read_ids(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            tok_path = tmp / "tokenizer.json"
            # Base tokens: 0..3; merge 1 = "ab" (id 4, ASCII); merge 2 = "ä¸" (id 5, non-ASCII byte);
            # merge 3 = "cd" (id 6, ASCII); added special "<think>" (id 8); placeholder (id 9).
            spec = {
                "model": {
                    "type": "BPE",
                    "vocab": {"a": 0, "b": 1, "c": 2, "d": 3, "ab": 4, "ä¸": 5, "cd": 6},
                    "merges": ["a b", "ä ¸", "c d"],
                },
                "added_tokens": [
                    {"id": 8, "content": "<think>", "special": False},
                    {"id": 9, "content": "<｜place▁holder▁no▁0｜>", "special": True},
                ],
            }
            tok_path.write_text(json.dumps(spec))
            # Pure BPE + non-placeholder specials prioritized before merges; placeholder last.
            ids_plain = packer.rank_vocab(16, 8, tokenizer=tok_path)
            self.assertEqual(ids_plain[:5], [0, 1, 2, 3, 8])
            self.assertEqual(ids_plain[5:], [4, 5, 6])
            self.assertNotIn(9, ids_plain)

            # With non_ascii_penalty=3.0, ASCII merge "cd" (rank 3) beats non-ASCII merge "ä¸" (rank 2*3=6).
            ids_ascii = packer.rank_vocab(16, 8, tokenizer=tok_path, non_ascii_penalty=3.0)
            self.assertEqual(ids_ascii[5:], [4, 6, 5])

            # Corpus frequencies override merge rank.
            freq_path = tmp / "freq.json"
            freq_path.write_text(json.dumps({"6": 50, "5": 10}))
            ids_freq = packer.rank_vocab(16, 6, tokenizer=tok_path, frequencies=freq_path)
            self.assertEqual(ids_freq[:2], [6, 5])

            # read_ids supports both JSON arrays and whitespace-separated ints.
            p_json = tmp / "ids.json"
            p_json.write_text("[10, 2, 7]")
            self.assertEqual(packer.read_ids(p_json), [10, 2, 7])
            p_txt = tmp / "ids.txt"
            p_txt.write_text("10 2\n7\n")
            self.assertEqual(packer.read_ids(p_txt), [10, 2, 7])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--head", type=Path, default=packer.RELEASE)
    p.add_argument("--fixtures", type=Path, default=FIXTURES)
    p.add_argument(
        "--exl-shard",
        type=Path,
        help="derive D4 logits and BF16 serving-head rows using dsv41_weights on PYTHONPATH",
    )
    p.add_argument("--exl-logits", type=Path, help="D4 FP32 scores in CASES order")
    p.add_argument("--rescore-head", type=Path, help="also evaluate a BF16 serving-head reconstruction")
    p.add_argument(
        "--out",
        type=Path,
        help="pack the qualifying lowest scan width, preferring a W8 rescore within the per-rank budget",
    )
    p.add_argument("--gold-dir", type=Path, help="write independent FP64 oracle records for the CUDA test")
    args = p.parse_args()
    if args.sweep:
        with tempfile.TemporaryDirectory() as work:
            sweep(args, Path(work))
    else:
        unittest.main(argv=[__file__])
