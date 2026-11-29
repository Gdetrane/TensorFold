"""Check OCP rounding and TP2 shard geometry."""
import math
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from dfly2_ref import BF, mxfp4
from dump_fixtures import raw_bytes
from hc_mxfp4 import HC, quantize_bf16, weight_key
from inspect_checkpoint import Entry
from repack_dfly2 import CORR, SPLIT_PROJECTIONS, layout, shard_axis


class PackingTests(unittest.TestCase):
    def test_round_to_even_signed_zero_saturation_and_row_scales(self):
        values = [0., -.0, .25, .75, 1.25, 1.75, 2.5, 3.5, 5., 7.5, -5., -7.5, -1., .5, -.25, -.75]
        row = torch.tensor(values * 2).to(BF)
        matrix = torch.stack((row, row * 8, torch.zeros_like(row)))
        codes, scales = quantize_bf16(raw_bytes(matrix), matrix.shape)
        expected = bytes.fromhex("80 20 42 64 76 fe 1a a8") * 2
        self.assertEqual(codes, expected * 2 + bytes(16))
        self.assertEqual(scales, bytes([127, 130, 0]))
        tiny = torch.tensor([math.ldexp(1., -128)] * 32, dtype=BF)
        self.assertEqual(quantize_bf16(raw_bytes(tiny), (1, 32)), (b"\x11"*16, b"\x00"))

    def test_independent_scalar_oracle(self):
        # Sweep the entire finite BF16 encoding space, including subnormals.
        magnitudes = (0., .5, 1., 1.5, 2., 3., 4., 6.)
        for sign in (0, 0x8000):
            words = [i | sign for i in range(0x7f80)]
            raw = struct.pack(f"<{len(words)}H", *words)
            codes, scales = quantize_bf16(raw, (1, len(words)))
            for g, scale in enumerate(scales):
                values = [struct.unpack("<f", struct.pack("<I", i << 16))[0] for i in words[g*32:g*32+32]]
                peak = max(map(abs, values))
                exponent = max(-127, math.floor(math.log2(peak)) - 2)
                self.assertEqual(scale, exponent + 127)
                for j, value in enumerate(values):
                    normalized = math.ldexp(abs(value), -exponent)
                    expected = min(range(8), key=lambda c: (abs(normalized - magnitudes[c]), c % 2))
                    actual = (codes[g*16+j//2] >> (4 * (j % 2))) & 15
                    self.assertEqual(actual, expected | (sign >> 12))

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            quantize_bf16(bytes(64), (2, 16))
        for word in (0x7fc1, 0xff80):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                quantize_bf16(struct.pack("<H", word) + bytes(62), (1, 32))

    def test_tp2_then_split_matches_full_matrix(self):
        gen = torch.Generator().manual_seed(231)
        with TemporaryDirectory() as tmp:
            entries, truth = {}, {}
            gate = CORR + "attention.block_gate.weight"
            for key in [*(weight_key(name) for name in HC), gate]:
                x = torch.randn(4, 128, generator=gen).to(BF)
                p = Path(tmp) / key
                p.write_bytes(raw_bytes(x))
                entries[key] = Entry(p, 0, x.nbytes, "BF16", (4, 128))
                if key == gate:
                    truth[key] = x
                else:
                    c, s = quantize_bf16(raw_bytes(x), x.shape)
                    truth[key] = mxfp4(torch.frombuffer(c, dtype=torch.uint8).view(4, 64),
                                       torch.frombuffer(s, dtype=torch.uint8).view(4, 4))
            for rank in (0, 1):
                for split in (False, True):
                    packed = {}
                    for key, dtype, shape, chunks in layout(entries, rank, split, truth.keys() - {gate}):
                        if key.startswith(CORR):
                            t = torch.frombuffer(bytearray(b"".join(chunks)),
                                                 dtype={"U8": torch.uint8, "BF16": BF}[dtype])
                            packed[key] = t.view(shape)
                    for key, x in truth.items():
                        axis = shard_axis(key)
                        expected = x if axis is None else x.chunk(2, axis)[rank]
                        parts = (".wh", ".we") if split and key.removeprefix(CORR) in SPLIT_PROJECTIONS else ("",)
                        pieces = []
                        for suffix in parts:
                            t = packed[key + suffix]
                            if key != gate:
                                t = mxfp4(t, packed[key.removesuffix(".weight") + ".scale" + suffix])
                            pieces.append(t)
                        self.assertTrue(torch.equal(expected, torch.cat(pieces, dim=1)), key)
