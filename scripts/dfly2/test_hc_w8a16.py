"""W8A16 byte format, TP2 layout and reference quantization tests."""
import json
import math
import os
import struct
import subprocess
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch
import repack_dfly2 as repacker
from dump_fixtures import SCRATCH, load_fixture, raw_bytes
from hc_w8a16 import BACKBONE_KEYS, HC_KEYS, pack_int8, reconstructed
from inspect_checkpoint import DEFAULT_MODEL, Entry, checkpoint, shard_entries


def decode(q, scale, shape):
    return (torch.frombuffer(bytearray(q), dtype=torch.int8).reshape(len(scale)//4, -1) *
            torch.frombuffer(bytearray(scale), dtype=torch.float32)[:, None]).reshape(shape)


class W8A16Tests(unittest.TestCase):
    def test_codes_round_to_even_and_scales(self):
        row = [127., -127., .5, -.5, 1.5, -1.5, 2.5, -2.5] * 4
        x = torch.tensor([row + [v/8 for v in row], [0.] * 64], dtype=torch.bfloat16)
        q, s = pack_int8(raw_bytes(x), x.shape, 32)
        expected = [127, -127, 0, 0, 2, -2, 2, -2] * 8 + [0] * 64
        self.assertEqual(bytes(q), struct.pack("<128b", *expected))
        self.assertEqual(struct.unpack("<4f", s), (1., .125, 0., 0.))

    def test_scalar_encoder_matches_tensor_oracle(self):
        # Include subnormals and values from every finite BF16 exponent.
        x = torch.arange(0x7f80, dtype=torch.int32).short().view(torch.bfloat16)
        matrix = torch.stack((x, -x))
        for group in (0, 32, 128):
            q, s = pack_int8(raw_bytes(matrix), matrix.shape, group)
            self.assertTrue(torch.equal(decode(q, s, matrix.shape), reconstructed(matrix, group, False)))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            pack_int8(struct.pack("<H", 0x7f80)*32, (1, 32), 32)
        with self.assertRaises(ValueError):
            pack_int8(bytes(64), (1, 32), 128)

    def check_rank(self, path, scope, group, split, rank, keys, truth):
        with path.open("rb") as f:
            meta = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))["__metadata__"]
        tag = f"g{group}" if group else "row"
        self.assertEqual(meta["quant_w8a16"], f"{scope}_{tag}" if keys else "none")
        packed = shard_entries(path)
        for key, gold in truth.items():
            axis = repacker.shard_axis(key)
            local = gold if axis is None else gold.chunk(2, axis)[rank]
            split_key = split and key.removeprefix(repacker.CORR) in repacker.SPLIT_PROJECTIONS
            pieces = []
            for suffix in ((".wh", ".we") if split_key else ("",)):
                if key in keys:
                    prefix = key.removesuffix(".weight") + suffix
                    q, s = (packed.pop(prefix + ext) for ext in (".qweight", ".scale"))
                    self.assertEqual((q.dtype, s.dtype), ("I8", "F32"))
                    self.assertEqual(s.shape, (q.shape[0], q.shape[1]//group) if group else (q.shape[0],))
                    pieces.append(decode(q.read(), s.read(), q.shape))
                else:
                    e = packed.pop(key + suffix)
                    self.assertEqual(e.dtype, "BF16")
                    pieces.append(torch.frombuffer(bytearray(e.read()), dtype=torch.bfloat16).view(e.shape))
            self.assertTrue(torch.equal(torch.cat(pieces, 1), local), key)
        self.assertFalse(packed)

    def test_scale_geometry_and_round_trip(self):
        gen = torch.Generator().manual_seed(23)
        block_gate = repacker.CORR + "attention.block_gate.weight"
        names = HC_KEYS + BACKBONE_KEYS + (block_gate,)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            entries, source = {}, {}
            for key in names:
                matrix = torch.randn(6, 512, generator=gen).bfloat16()
                path = base / key
                path.write_bytes(raw_bytes(matrix))
                source[key] = matrix
                entries[key] = Entry(path, 0, matrix.nbytes, "BF16", tuple(matrix.shape))
            # Isolate dense packing from the fixed 128-expert banks. Exercise
            # the real writer, independent payload-size check and shard reader.
            layout = repacker.layout

            def dense(*args):
                return (item for item in layout(*args) if ".ffn.experts." not in item[0])

            size = sum(2*math.prod(repacker.local_shape(e.shape, repacker.shard_axis(key)))
                       for key, e in entries.items())
            with patch.object(repacker, "layout", dense), patch.object(repacker, "RANK_BYTES", size):
                for scope in ("none", "hc", "all"):
                    keys = set({"none": (), "hc": HC_KEYS, "all": HC_KEYS + BACKBONE_KEYS}[scope])
                    for group in ((0, 32, 128) if keys else (0,)):
                        truth = {k: reconstructed(source[k], group, False) if k in keys else source[k]
                                 for k in names}
                        for split, rank in product((False, True), (0, 1)):
                            path = base / f"{scope}-{group}-{split}-{rank}.safetensors"
                            repacker.write_rank(path, entries, rank, split, quant_w8a16=scope, group=group)
                            self.check_rank(path, scope, group, split, rank, keys, truth)

    def test_conflicting_encodings(self):
        with self.assertRaisesRegex(ValueError, "overlapping"):
            repacker.repack(None, None, quant_hc="mxfp4", quant_w8a16="hc")

    @unittest.skipUnless(os.environ.get("W8A16_TEST_BIN"), "set W8A16_TEST_BIN for the real CUDA projection")
    def test_real_cuda_projection(self):
        entry = checkpoint(DEFAULT_MODEL)[HC_KEYS[0]]
        n, k = 8, entry.shape[1]
        weights = entry.read(2*n*k)
        x = load_fixture(SCRATCH / "fixtures/hc_linear_fixture")["x"]
        for group in (0, 32, 128):
            q, s = pack_int8(weights, (n, k), group)
            # FP64 product of the stored codes and scales, with no intermediate BF16 rounding.
            w = torch.frombuffer(q, dtype=torch.int8).double().view(-1, group or k)
            scale = torch.frombuffer(s, dtype=torch.float32).double().view(-1, 1)
            ref = x.double() @ (w * scale).view(n, k).T
            proc = subprocess.run([os.environ["W8A16_TEST_BIN"], "--projection", str(n), str(k), str(group)],
                                  input=b"".join((raw_bytes(x), q, s)), stdout=subprocess.PIPE, check=True)
            for dtype, data in ((torch.float32, proc.stdout[:4*n*4]), (torch.bfloat16, proc.stdout[4*n*4:])):
                out = torch.frombuffer(bytearray(data), dtype=dtype).view_as(ref)
                gold = ref.to(dtype)
                error = (out.double() - gold.double()).abs().max().item()
                cosine = torch.nn.functional.cosine_similarity(out.double(), gold.double(), dim=1).min().item()
                top1 = (out.argmax(1) == gold.argmax(1)).sum().item()
                print(f"G={group} {dtype} max_abs={error:.15g} worst_cos={cosine:.16g} top1={top1}/4")
                self.assertEqual(error, 0)
                self.assertEqual(top1, 4)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
