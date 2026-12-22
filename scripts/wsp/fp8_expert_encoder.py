#!/usr/bin/env python3
"""Compile one routed TP2 expert for TensorFold Direct-FP8 using NumPy.

Pass --shards rank0.fp8.tffpw rank1.fp8.tffpw --tables pw_fp8_tables.bin
--expert E --weights full.npz --output expert.wsp. Use gate/up/down keys,
shaped [2304,5120], [2304,5120], [5120,2304], or two rank-local NPZs.
Use --bf16-bits for NPZs carrying raw uint16 BF16. The Python API also
accepts BF16 arrays and tensors. Weights and the table are read only.

The table contains the actual E4M3FN pairs (including any E-Means K4
replacement). Search uses their existing cosets, without fitting a table.
"""

from __future__ import annotations

import argparse
import hashlib
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

if __package__:
    from . import patch_format as pf
else:
    import patch_format as pf

DEFAULT_BEAM = 64
MUL = np.uint32(0x9E3779B1)
SEED = np.uint32(0x13579BDF)
HEADER = struct.Struct("<8I6Q32x32s")
META = struct.Struct("<II3Q3I12xII")
NAMES = ("gate", "up", "down")
# Physical lane order of the four 4-column groups for each of the 8 row pairs.
LANES = [(t & 1) + 2 * (g & 3) + 4 * (t & 2) + 4 * (g & 4) for g in range(8) for t in range(4)]


@dataclass(frozen=True)
class Target:
    layer: int
    rank: int
    expert: int
    b_bits: int
    down_bits: int
    hidden: int = 5120
    inter: int = 1152

    def __post_init__(self):
        pf.check_routed_expert(self.expert)

    @classmethod
    def read(cls, path: Path, expert: int, rank: int) -> Target:
        """Read only TfpwHeader and the selected 64-byte TfpwExpertMeta."""
        pf.check_routed_expert(expert)
        if rank not in (0, 1) or not path.name.endswith(".fp8.tffpw"):
            raise ValueError("expected a TP2 Direct-FP8 routed expert (0..383)")
        with path.open("rb") as f:
            (magic, ver, layer, ne, nt, d, inter, _, _, nw, ns, mo, so, wo, tag) = HEADER.unpack(f.read(HEADER.size))
            if (
                (magic, ver, ne, nt, d, inter) != (0x57504654, 3, 385, 1155, 5120, 1152)
                or layer >= 40
                or not tag.split(b"\0")[0].endswith(f"tp2.r{rank}".encode())
            ):
                raise ValueError("wrong TFPW version, shape, layer or rank")
            if (
                so % 16384
                or wo % 16384
                or mo < HEADER.size
                or mo + ne * META.size > so
                or so + 2 * ns > wo
                or wo + 4 * nw > path.stat().st_size
            ):
                raise ValueError("invalid TFPW sections")
            f.seek(mo + META.size * expert)
            bits, _, gw, uw, dw, gs, us, ds, down, _ = META.unpack(f.read(META.size))
        down = down or bits
        if bits not in (2, 3, 4) or down not in (2, 3, 4):
            raise ValueError("Direct-FP8 has no 5-bit routed codebook")
        for off, sc, k in zip((gw, uw, dw), (gs, us, ds), (bits, bits, down)):
            if off + d * inter * k // 32 > nw or sc + d * inter // 16384 > ns:
                raise ValueError("expert exceeds shard sections")
        return cls(layer, rank, expert, bits, down, d, inter)


def as_matrix(w, bf16_bits=False):
    if hasattr(w, "detach"):
        w = w.detach().float().cpu().numpy()
    w = np.asarray(w)
    if bf16_bits and w.dtype == np.uint16:
        w = (w.astype(np.uint32) << 16).view(np.float32)
    if w.dtype.kind != "f" and w.dtype.name != "bfloat16":
        raise ValueError("expected floating point weights or explicit BF16 bits")
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2 or any(n == 0 or n % 128 for n in w.shape) or not np.isfinite(w).all():
        raise ValueError("expected a finite matrix of complete 128x128 tiles")
    return w


@lru_cache(None)
def signs(n, seed):
    neg = ((np.arange(n, dtype="u4") ^ np.uint32(seed)) * MUL) >> 31
    return 1 - 2 * neg.astype("f")


@lru_cache(None)
def hadamard():
    h = np.ones((1, 1), dtype="f")
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return h * np.float32(128**-0.5)


def rotate(w, inverse=False):
    """Orthogonal 128x128 blocks. Sign indices restart on each TP rank."""
    r, c = w.shape
    left, right = signs(r, 0x9E3779B9)[:, None], signs(c, 0x12345678)
    h = hadamard()
    z = w if inverse else w * left * right
    z = (z.reshape(-1, 128) @ h).reshape(r, c)
    z = (h @ z.reshape(-1, 128, c)).reshape(r, c)
    return z * left * right if inverse else z


def pack(symbols, bits):
    """MSB-first symbols. K3 interleaves by word, K2/K4 by uint4."""
    strips, lanes, steps = symbols.shape
    a = symbols.reshape(strips, lanes, steps // 32, 32).transpose(0, 2, 1, 3)
    raw = np.unpackbits(a[..., None], axis=-1)[..., -2 * bits :]
    words = np.packbits(raw.reshape(*a.shape[:3], -1), axis=-1).view(">u4")
    if bits == 3:
        wire = words.transpose(0, 1, 3, 2)
    else:
        wire = words.reshape(*a.shape[:3], -1, 4).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(wire, dtype="<u4").ravel()


def decode_unit(words, bits, rows, cols, lut):
    """Follow the CUDA history across all column tiles in each packed lane."""
    shape = (rows // 16, cols // 128)
    words = np.asarray(words, dtype="<u4")
    if bits == 3:
        w = words.reshape(*shape, 6, 32).transpose(0, 3, 1, 2)
    else:
        w = words.reshape(*shape, bits // 2, 32, 4).transpose(0, 3, 1, 2, 4)
    raw = w.reshape(shape[0], 32, -1).astype(">u4", order="C").view("u1")
    width, log = 2 * bits, len(lut).bit_length() - 1
    stream = np.unpackbits(raw, axis=-1).reshape(shape[0], 32, -1, width)
    symbols = np.packbits(stream, axis=-1)[..., 0] >> (8 - width)
    state = SEED ^ (np.arange(32, dtype="u4") * MUL)
    ids = np.empty(symbols.shape, dtype="u2")
    for j in range(cols // 4):
        sym = symbols[:, :, j].astype("u4")
        ids[:, :, j] = ((state * MUL) >> (32 - log)) ^ (sym << (log - width))
        state = (state << width) | sym
    pairs = lut[ids[:, LANES]].reshape(shape[0], 8, 4, cols // 16, 2, 4)
    return pairs.transpose(0, 4, 1, 3, 2, 5).reshape(rows, cols)


def tiles(w):
    r, c = w.shape
    return w.reshape(r // 128, 128, c // 128, 128).transpose(0, 2, 1, 3)


class Codec:
    def __init__(self, data: bytes):
        if len(data) != 13328 or struct.unpack_from("<4sIff", data) != (b"FP8T", 1, 96.0, np.float32(1 / 96)):
            raise ValueError("invalid Direct-FP8 table header")
        self.sha256 = hashlib.sha256(data).hexdigest()
        codes = np.frombuffer(data, dtype="u1", offset=16)
        if ((codes & 127) == 127).any():
            raise ValueError("NaN in E4M3FN table")
        e = ((codes >> 3) & 15).astype("i4")
        f = (codes & 7).astype("f")
        value = np.where(e, np.ldexp(1 + f / 8, e - 7), f / 512)
        pairs = (np.where(codes >= 128, -value, value) * np.float32(1 / 96)).reshape(-1, 2)
        self.tables = {2: pairs[:512], 3: pairs[512:2560], 4: pairs[2560:]}
        self.grids = {}

    def grid(self, bits):
        """Four nearest candidates in each coset, rescored at the exact pair."""
        if bits not in self.grids:
            lut = self.tables[bits]
            cosets = len(lut) >> (2 * bits)
            grid = np.empty((4096, cosets, 4), dtype="u2")
            x, y = np.meshgrid(*[(np.arange(64, dtype="f") - 31.5) / 8] * 2)
            for i in range(cosets):
                a, b = lut[i::cosets].T
                dist = (x.reshape(-1, 1) - a) ** 2 + (y.reshape(-1, 1) - b) ** 2
                grid[:, i] = np.argpartition(dist, 3, axis=1)[:, :4] * cosets + i
            self.grids[bits] = grid
        return self.grids[bits]

    def _search(self, pairs, bits, beam):
        # Independent streams, with backpointers for the best path per lane.
        lut, grid = self.tables[bits], self.grid(bits)
        width, log = 2 * bits, len(lut).bit_length() - 1
        shift = log - width
        n, steps, _ = pairs.shape
        idx = np.arange(n)[:, None]
        state = SEED ^ ((idx.astype("u4") % 32) * MUL)
        cost = np.zeros((n, 1), "f")
        links = np.empty((steps, n, beam), "u2")
        for j, xy in enumerate(pairs.swapaxes(0, 1)):
            cell = np.clip(xy * 8 + 32, 0, 63).astype("i4")
            h = (state * MUL) >> (32 - log)
            cand = grid[(cell[:, 0] + 64 * cell[:, 1])[:, None], h & (grid.shape[1] - 1)]
            err = lut[cand] - xy[:, None, None, :]
            scores = (cost[..., None] + err[..., 0] ** 2 + err[..., 1] ** 2).reshape(n, -1)
            keep = min(beam, scores.shape[1])
            best = np.argpartition(scores, keep - 1, axis=1)[:, :keep]
            parent = best // 4
            sym = (cand.reshape(n, -1)[idx, best] ^ h[idx, parent]) >> shift
            state = (state[idx, parent] << width) | sym
            cost = scores[idx, best]
            links[j, :, :keep] = (parent << 8) | sym
        path = cost.argmin(axis=1)
        result = np.empty((n, steps), "u1")
        for j in reversed(range(steps)):
            link = links[j, :, :][idx[:, 0], path]
            result[:, j] = link & 255
            path = link >> 8
        return result

    def encode(self, w, bits, beam=DEFAULT_BEAM, scale_factor=1.0):
        """Return (scales_f16, packed_words_u32) for one rank-local matrix."""
        if bits not in self.tables or not 1 <= beam <= 128 or not 0 < scale_factor < float("inf"):
            raise ValueError("invalid bit width, beam or initial scale")
        z = rotate(as_matrix(w))
        rows, cols = z.shape
        rms = np.sqrt(np.mean(tiles(z) ** 2, axis=(2, 3), dtype="d"))
        scale = np.maximum(1e-6, rms * scale_factor).astype("<f2").astype("f")
        if not np.isfinite(scale).all():
            raise ValueError("unrepresentable tile scale")
        unit = z.copy()
        tiles(unit)[:] /= scale[:, :, None, None]
        pairs = unit.reshape(rows // 16, 2, 8, cols // 16, 4, 4).transpose(0, 2, 4, 3, 1, 5)
        streams = pairs.reshape(rows // 16, 32, cols // 4, 2)[:, np.argsort(LANES)]
        symbols = np.empty(streams.shape[:-1], dtype="u1")
        # Bound path history memory even for full-width W1/W3.
        batch = max(1, (32 << 20) // (32 * (cols // 4) * beam * 2))
        for start in range(0, len(streams), batch):
            block = streams[start : start + batch]
            out = self._search(block.reshape(-1, cols // 4, 2), bits, beam)
            symbols[start : start + batch] = out.reshape(block.shape[:-1])
        words = pack(symbols, bits)
        unit = decode_unit(words, bits, rows, cols, self.tables[bits])
        # Closed-form least-squares tile scales. Zero tiles stay exactly zero.
        num = tiles(unit * z).sum(axis=(2, 3), dtype="d")
        den = tiles(unit * unit).sum(axis=(2, 3), dtype="d")
        if np.any((rms > 0) & (den == 0)):
            raise ValueError("degenerate codebook")
        scales = np.divide(num, den, out=np.zeros_like(num), where=den > 0).astype("<f2")
        if not np.isfinite(scales).all():
            raise ValueError("unrepresentable fitted scale")
        return scales, words

    def dequantize(self, scales, words, bits):
        scales = np.asarray(scales, dtype="<f2")
        rows, cols = (n * 128 for n in scales.shape)
        unit = decode_unit(words, bits, rows, cols, self.tables[bits])
        tiles(unit)[:] *= scales[:, :, None, None]
        return rotate(unit, inverse=True)


def quality(w, q):
    a, b = w.astype("d").ravel(), q.astype("d").ravel()
    return np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)), 10 * np.log10(np.dot(a, a) / np.sum((a - b) ** 2))


def compile_expert(codec, targets, matrices, beam=DEFAULT_BEAM):
    """Build both ranks together, so the digest and replicated ops agree."""
    if (
        len(targets) != 2
        or [t.rank for t in targets] != [0, 1]
        or len({(t.layer, t.expert, t.hidden, t.inter) for t in targets}) != 1
        or len(matrices) not in (1, 2)
    ):
        raise ValueError("expected matching rank 0/1 targets and one full or two local experts")
    pf.check_routed_expert(targets[0].expert)
    builder = pf.WspPatchBuilder()
    for t in targets:
        for name in NAMES:
            down = name == "down"
            w = as_matrix(matrices[t.rank if len(matrices) == 2 else 0][name])
            inter = t.inter * (2 if len(matrices) == 1 else 1)
            if w.shape != ((t.hidden, inter) if down else (inter, t.hidden)):
                raise ValueError(f"{name} shape {w.shape} does not match target")
            if len(matrices) == 1:
                w = np.split(w, 2, axis=int(down))[t.rank]
            scales, words = codec.encode(w, t.down_bits if down else t.b_bits, beam)
            builder.add_tfpw_mat_replace(t.layer, t.rank, t.expert, name, scales, words)
    return builder.to_bytes({"direct_fp8_sha256": codec.sha256})


def synthetic_table():
    # Portable ABI fixture. Golden-angle points with Gaussian radial quantiles,
    # independent angular offsets per coset, snapped to E4M3FN.
    rng = np.random.default_rng(42)
    c = np.arange(127)
    values = np.where(c < 8, c / 512, np.ldexp(1 + (c & 7) / 8, (c >> 3) - 7))
    data = bytearray(struct.pack("<4sIff", b"FP8T", 1, 96, 1 / 96))
    for bits, cosets in ((2, 32), (3, 32), (4, 16)):
        i = np.arange(1 << (2 * bits))[:, None]
        radius = 1.15 * np.sqrt(-2 * np.log1p(-(i + rng.random((1, cosets))) / len(i)))
        theta = i * (np.pi * (3 - np.sqrt(5))) + rng.uniform(0, 2 * np.pi, (1, cosets))
        x = (96 * radius[..., None] * np.stack((np.cos(theta), np.sin(theta)), axis=-1)).ravel()
        hi = np.searchsorted(values, abs(x)).clip(1, 126)
        codes = hi - (abs(x) - values[hi - 1] < values[hi] - abs(x))
        data.extend((codes | ((x < 0) << 7)).astype("u1").tobytes())
    return bytes(data)


def check_layout(codec, rng, bits):
    """Scalar CUDA addressing oracle, including a history crossing bc=0 -> 1."""
    symbols = rng.integers(1 << (2 * bits), size=(8, 32, 64), dtype="u1")
    words = pack(symbols, bits)
    assert words.size == (128 // 16) * (256 // 128) * 2 * bits * 32
    lut = codec.tables[bits]
    log = len(lut).bit_length() - 1
    decoded = decode_unit(words, bits, 128, 256, lut)
    for lane in range(32):
        row = ((lane >> 1) & 3) + ((lane >> 2) & 4)
        group = (lane & 1) + ((lane >> 2) & 2)
        state = 0x13579BDF ^ ((lane * 0x9E3779B1) & 0xFFFFFFFF)
        for bc in range(2):
            stream = 0
            for j in range(2 * bits):
                offset = 32 * j + lane if bits == 3 else 128 * (j // 4) + 4 * lane + j % 4
                stream = (stream << 32) | int(words[64 * bits * bc + offset])
            for j in range(32):
                sym = (stream >> ((31 - j) * 2 * bits)) & ((1 << (2 * bits)) - 1)
                assert sym == symbols[0, lane, bc * 32 + j]
                idx = (sym << (log - 2 * bits)) ^ (((state * 0x9E3779B1) & 0xFFFFFFFF) >> (32 - log))
                r = row + 8 * ((j // 2) % 2)
                col = bc * 128 + (j // 4) * 16 + 4 * group + 2 * (j % 2)
                assert np.array_equal(decoded[r, col : col + 2], lut[idx])
                state = ((state << (2 * bits)) | sym) & 0xFFFFFFFF


def self_test(table=None):
    rng = np.random.default_rng(1214)
    codec = Codec(table.read_bytes() if table else synthetic_table())
    print("table", codec.sha256, "(supplied)" if table else "(synthetic)")
    assert (HEADER.size, META.size) == (144, 64)
    for expert in (-1, 384, 385):
        with np.testing.assert_raises(ValueError):
            Target(24, 0, expert, 3, 4)
    for seed in (0x12345678, 0x9E3779B9):
        expected = [1 - 2 * ((((i ^ seed) * 0x9E3779B1) >> 31) & 1) for i in range(5120)]
        np.testing.assert_array_equal(signs(5120, seed), expected)
    print("FWHT row and column signs OK")
    for bits in (2, 3, 4):
        check_layout(codec, rng, bits)
    print("K2/K3/K4 scalar layout, lane permutation and tile history OK")
    targets = [Target(24, rank, 383, 3, 4, 256, 128) for rank in range(2)]
    # Measure a complete *fresh* 3/3/4-bit expert without conditioning on a
    # codebook. Report projection errors too: 3-bit Gaussian SQNR is lower.
    rng = np.random.default_rng(1214)
    matrices = {k: [] for k in NAMES}
    for rank in range(2):
        signals, reconstructions = [], []
        for name in NAMES:
            down = name == "down"
            bits = 4 if down else 3
            w = rng.standard_normal((256, 128) if down else (128, 256), dtype="f") * 0.02
            np.testing.assert_allclose(rotate(rotate(w), inverse=True), w, atol=1e-6)
            prior = codec.dequantize(*codec.encode(w, bits), bits)
            signals.append(w.ravel())
            reconstructions.append(prior.ravel())
            cos, db = quality(w, prior)
            print(f"TP{rank} fresh {name} K{bits} cos={cos:.6f} SQNR={db:.3f} dB")
            matrices[name].append(w if down else prior)
        cos, db = quality(np.concatenate(signals), np.concatenate(reconstructions))
        print(f"TP{rank} fresh expert K3/K3/K4 cos={cos:.6f} SQNR={db:.3f} dB")
        assert cos > 0.99 and db > 18, (cos, db)

    # Repatch existing K3 weights with a dense random edit (8% RMS).
    # Exercise full-to-local sharding, FP16, BF16 and fresh FP32 down.
    for name in NAMES:
        w = np.concatenate(matrices[name], axis=int(name == "down"))
        if name != "down":
            w = w + 0.0016 * rng.standard_normal(w.shape, dtype="f")
        if name == "gate":
            w = w.astype("<f2")
        if name == "up":
            w = as_matrix((w.view("u4") >> 16).astype("u2"), bf16_bits=True)
        matrices[name] = w
    patch = pf.read_patch_bytes(compile_expert(codec, targets, [matrices]))
    assert patch["flags"] == pf.FLAG_CRC32 and "ops_sha256" in patch["meta"]
    assert len(patch["ops"]) == 6 and patch["meta"]["direct_fp8_sha256"] == codec.sha256
    for op in patch["ops"]:
        name = ("down", "gate", "up")[op.arg2]
        bits = 4 if name == "down" else 3
        ref = np.split(matrices[name], 2, axis=int(name == "down"))[op.arg0]
        ns, nw = struct.unpack_from("<II", op.payload)
        assert op.op_type == 8 and op.arg1 == 383 and ns == 2 and nw == ref.size * bits // 32
        scales = np.frombuffer(op.payload, "<f2", ns, 8).reshape(ref.shape[0] // 128, -1)
        words = np.frombuffer(op.payload, "<u4", nw, 8 + 2 * ns)
        cos, db = quality(ref, codec.dequantize(scales, words, bits))
        label = "edited" if bits == 3 else "fresh"
        print(f"TP{op.arg0} {label} {name} K{bits} cos={cos:.6f} SQNR={db:.3f} dB")
        assert cos > 0.99 and db > 18, (cos, db)
    print("WSPP0001 TP2 six-matrix round trip OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--shards", nargs=2, type=Path)
    parser.add_argument("--expert", type=int)
    parser.add_argument("--weights", nargs="+", type=Path)
    parser.add_argument("--bf16-bits", action="store_true")
    parser.add_argument("--beam", type=int, default=DEFAULT_BEAM)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.expert is not None:
        try:
            pf.check_routed_expert(args.expert)
        except ValueError as exc:
            parser.error(str(exc))
    if args.self_test:
        return self_test(args.tables)
    if not (
        args.shards
        and args.tables
        and args.weights
        and args.expert is not None
        and args.output
        and args.output.suffix == ".wsp"
    ):
        parser.error("need --tables --shards --expert --weights --output FILE.wsp")
    targets = [Target.read(path, args.expert, rank) for rank, path in enumerate(args.shards)]
    codec = Codec(args.tables.read_bytes())
    matrices = []
    for path in args.weights:
        with np.load(path, allow_pickle=False) as archive:
            matrices.append({k: as_matrix(archive[k], args.bf16_bits) for k in NAMES})
    raw = compile_expert(codec, targets, matrices, args.beam)
    with args.output.open("xb") as f:
        f.write(raw)
    print(f"{args.output} {len(raw)} bytes SHA256 {hashlib.sha256(raw).hexdigest()}")


if __name__ == "__main__":
    main()
