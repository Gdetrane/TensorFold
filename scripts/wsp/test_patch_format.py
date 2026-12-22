"""Unit tests for scripts/wsp/patch_format.py (pure stdlib + optional numpy)."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

if __package__:
    from . import patch_format as pf
else:
    import patch_format as pf


class PatchFormatTest(unittest.TestCase):
    def setUp(self) -> None:
        self.shape = pf.ModelShape(layers=2, hidden=256, experts=4, hc=4, world=2)

    def test_checksums_match_zig_golden_and_reject_bit_flips(self) -> None:
        b = pf.WspPatchBuilder().add_loop_pass_gain(24, 2, 0.5)
        raw = b.to_bytes()
        _, _, count, flags, meta_len, crc = pf.PATCH_HEADER_STRUCT.unpack_from(raw)
        self.assertEqual((count, flags, crc), (1, 1, 0xB10DAE91))
        self.assertEqual(zlib.crc32(raw[:24] + bytes(8) + raw[32:]), crc)
        end = 32 + meta_len
        meta = json.loads(raw[32:end])
        self.assertEqual(meta["ops_sha256"], hashlib.sha256(raw[end:]).hexdigest())
        self.assertEqual(pf.read_patch_bytes(raw)["meta"], meta)
        for at in (12, 24, 35, end, len(raw) - 1):
            with self.subTest(at=at), self.assertRaisesRegex(ValueError, "CRC32"):
                damaged = bytearray(raw)
                damaged[at] ^= 1
                pf.read_patch_bytes(damaged, validate=False)
        damaged = bytearray(raw)
        damaged[-1] ^= 1
        damaged[24:32] = bytes(8)
        struct.pack_into("<I", damaged, 24, zlib.crc32(damaged))
        with self.assertRaisesRegex(ValueError, "ops_sha256"):
            pf.read_patch_bytes(damaged)

    def test_legacy_and_reserved_fields(self) -> None:
        b = pf.WspPatchBuilder().add_loop_pass_gain(35, 3, 1)
        raw = b.to_bytes(include_checksums=False)
        self.assertEqual(raw[16:32], bytes(16))
        parsed = pf.read_patch_bytes(raw)
        self.assertEqual(parsed["flags"], 0)
        self.assertEqual(parsed["ops"], b.ops)
        label = b.to_bytes("old label", include_checksums=False)
        self.assertEqual(pf.read_patch_bytes(label)["meta"], "old label")
        self.assertEqual(pf.read_patch_bytes(b.to_bytes("new label"))["meta"]["description"], "new label")
        for flags, reserved in ((0, 1), (0, 1 << 32), (1, 1 << 32), (2, 0), (3, 0)):
            with self.subTest(flags=flags, reserved=reserved), self.assertRaises(ValueError):
                bad = bytearray(raw)
                struct.pack_into("<IIQ", bad, 16, flags, 0, reserved)
                pf.read_patch_bytes(bad)
        with self.assertRaisesRegex(ValueError, "trailing"):
            pf.read_patch_bytes(raw + b"\0")

    def test_ops_sha256_verified_even_without_crc(self) -> None:
        correct = hashlib.sha256(b"").hexdigest()
        for value in (correct, "a" * 64, "z" * 64, "", None, 42):
            meta = json.dumps({"ops_sha256": value}).encode()
            raw = pf.PATCH_HEADER_STRUCT.pack(pf.PATCH_MAGIC, 1, 0, 0, len(meta), 0) + meta
            if value == correct:
                self.assertEqual(pf.read_patch_bytes(raw)["ops"], [])
            else:
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "ops_sha256"):
                    pf.read_patch_bytes(raw)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pf.WspPatchBuilder().to_bytes('{"ops_sha256":false,"ops_sha256":null}')

    def test_op8_only_accepts_routed_slots(self) -> None:
        b = pf.WspPatchBuilder()
        for expert in (0, 383):
            b.add_tfpw_mat_replace(25, pf.ALL_RANKS, expert, "gate", [1], [1])
        self.assertEqual(pf.read_patch_bytes(b.to_bytes())["ops"], b.ops)
        for shape, expert in (
            (self.shape, 4),
            (pf.DEFAULT_SHAPE, -1),
            (pf.DEFAULT_SHAPE, 384),
            (pf.DEFAULT_SHAPE, 385),
            (pf.ModelShape(experts=385), 384),
        ):
            with self.subTest(expert=expert):
                with self.assertRaisesRegex(ValueError, "routed expert"):
                    pf.WspPatchBuilder(shape).add_tfpw_mat_replace(0, 0, expert, "down", [1], [0])
                with self.assertRaisesRegex(ValueError, "routed expert"):
                    pf.validate_op(pf.PatchOp(8, 0, 0, expert, 0, bytes(8)), shape)
        raw = bytearray(b.to_bytes(include_checksums=False))
        struct.pack_into("<H", raw, 32 + 4, 384)
        with self.assertRaisesRegex(ValueError, "routed expert"):
            pf.read_patch_bytes(raw)

    def test_all_eight_ops_roundtrip_and_summary(self) -> None:
        b = pf.WspPatchBuilder(self.shape)
        b.add_router_bias(0, [0.1, -0.2, 0.0, 0.3], target="both")
        b.add_router_weight_lowrank(0, [[1.0], [0.0], [0.0], [0.0]], [[0.5] + [0.0] * 255], rank=1)
        b.add_router_weight_dense(0, [0.0] * (4 * 256))
        b.add_expert_scale(0, [1.0, 1.25, 1.0, 0.75, 1.05], target="down")
        b.add_expert_down_band_scale(0, 1, [1.0, 1.5])
        b.add_norm_affine("ffn", "mul", [1.0] * 256, layer=0)
        b.add_norm_affine("final", "add", [0.0] * 256)
        b.add_mhc(0, "ffn", "scale", [0.0, 0.25, 0.0])
        b.add_tfpw_mat_replace(
            0, rank=0, expert=2, mat="down", scales_f16=[1.5, 2.0], words_u32=[0x12345678, 0x9ABCDEF0]
        )

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "test.wsp"
            info = b.write(out, meta={"exp": "unit", "family": 2})
            self.assertEqual(info["num_ops"], 9)
            summary = pf.summarize_patch(out, shape=self.shape)
            self.assertEqual(summary["num_ops"], 9)
            self.assertEqual(summary["meta"]["exp"], "unit")
            self.assertFalse(summary["ops"][0]["is_noop"])
            self.assertTrue(summary["ops"][2]["is_noop"])  # all-zero dense router weight
            self.assertTrue(summary["ops"][5]["is_noop"])  # all-one norm mul
            self.assertTrue(summary["ops"][6]["is_noop"])  # all-zero final norm add
            self.assertEqual(summary["ops"][8]["n_scales"], 2)
            self.assertEqual(summary["ops"][8]["n_words"], 2)

    def test_noop_control_matches_zig_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "control.wsp"
            cli = [sys.executable, "-S", pf.__file__]
            subprocess.run([*cli, "make-noop", "--out", path], capture_output=True, check=True)
            summary = json.loads(subprocess.check_output([*cli, "summarize", path]))
            raw = path.read_bytes()
        self.assertEqual(summary["num_ops"], 5)
        self.assertTrue(all(op["is_noop"] for op in summary["ops"]))
        self.assertEqual(len(raw), 44272)
        self.assertEqual(pf.read_patch_bytes(raw)["file_crc32"], 383376848)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), "88d2b82097ed8241406c592aa8d33d642d01cbdae381b4c4834be51fed4c0769")

    def test_rejects_nan_and_trailing_bytes(self) -> None:
        b = pf.WspPatchBuilder(self.shape)
        with self.assertRaises(ValueError):
            b.add_router_bias(0, [float("nan"), 0.0, 0.0, 0.0])
        b.add_router_bias(0, [0.0, 0.0, 0.0, 0.0])
        raw = b.to_bytes()
        with self.assertRaises(ValueError):
            pf.read_patch_bytes(raw + b"\x00", shape=self.shape)

    def test_mhc_and_pass_gain(self) -> None:
        b = pf.WspPatchBuilder()
        b.add_mhc_scale(24, "ffn", "scale", [1, 0.75, 1])
        b.add_mhc_scale(35, "attn", "base", [1] * 24)
        b.add_loop_pass_gain(24, 2, 0.625).add_loop_pass_gain(35, 3, 0)
        ops = pf.read_patch_bytes(b.to_bytes())["ops"]
        self.assertEqual([o.op_type for o in ops], [9, 9, 10, 10])
        self.assertEqual(struct.unpack("<3f", ops[0].payload), (1, 0.75, 1))
        for args in [(23, 2, 1), (36, 3, 1), (30, 1, 0), (30, 4, 0.5), (30, 2, 1.1), (30, 2, float("inf"))]:
            with self.assertRaises(ValueError):
                b.add_loop_pass_gain(*args)
        for v in ([1], [1, float("nan"), 1]):
            with self.assertRaises(ValueError):
                b.add_mhc_scale(0, "ffn", "scale", v)
        for op in [pf.PatchOp(9, 0, 40, 1, 0, bytes(12)), pf.PatchOp(9, 1, 0, 3, 0, b"")]:
            with self.assertRaises(ValueError):
                pf.validate_op(op)

    def test_output_with_and_without_logits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "trace"
            for logits in (False, True):
                head = pf.RECORD_HEADER_STRUCT.pack(pf.RECORD_MAGIC, 24, 1, 6, 8, 77, 11, 0)
                data = struct.pack("<H6xf2H", 1, 0.5, 0x3F80, 0x4000)
                if logits:
                    data += struct.pack("<2f", 0.25, -0.25)
                rec = head + data + struct.pack("<2H", 0x4040, 0xC000)
                hdr = pf.TRACE_HEADER_STRUCT.pack(
                    pf.TRACE_MAGIC, 1, 2 | logits, 2, 2, 1, 40, 1 << 24, len(rec), bytes(20)
                )
                path.write_bytes(hdr + rec)
                out = pf.load_layer_trace(path, as_numpy=False)
                self.assertEqual(out["y_moe_out"], [[3.0, -2.0]])
                self.assertEqual(out["loop_pass"], [2])
                self.assertEqual(out["router_logits"], [[0.25, -0.25]] if logits else None)
                try:
                    import numpy as np
                except ImportError:
                    pass
                else:
                    np.testing.assert_array_equal(pf.load_layer_trace(path)["y_moe_out"], out["y_moe_out"])
                for bad in (rec[:-1], rec[:7] + bytes(1) + rec[8:]):
                    path.write_bytes(hdr + bad)
                    with self.assertRaises(ValueError):
                        list(pf.iter_trace_records(path))

    def test_trace_reader_exact_abi(self) -> None:
        d_model, num_experts, top_k, num_layers = 8, 4, 6, 4
        wts_off = (32 + top_k * 2 + 7) & ~7  # 48
        x_off = wts_off + top_k * 4  # 72
        logits_off = x_off + d_model * 2  # 88
        rec_bytes = logits_off + num_experts * 4  # 104

        hdr = pf.TRACE_HEADER_STRUCT.pack(
            pf.TRACE_MAGIC,
            pf.TRACE_VERSION,
            1,  # has_logits
            d_model,
            num_experts,
            top_k,
            num_layers,
            (1 << 1),
            rec_bytes,
            b"\x00" * 20,
        )
        rec_hdr = pf.RECORD_HEADER_STRUCT.pack(pf.RECORD_MAGIC, 1, 0, 0, 42, 999, 7, 0)
        ids = struct.pack(f"<{top_k}H", 0, 1, 2, 3, 0, 1)
        pad = b"\x00" * (wts_off - 32 - top_k * 2)
        wts = struct.pack(f"<{top_k}f", 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)
        # BF16 for 1.0 = 0x3f80, 2.0 = 0x4000
        x_bf16 = struct.pack(f"<{d_model}H", 0x3F80, 0x4000, 0x3F80, 0x4000, 0, 0, 0, 0)
        logits = struct.pack(f"<{num_experts}f", 1.25, -0.5, 2.0, 0.0)
        rec = rec_hdr + ids + pad + wts + x_bf16 + logits
        self.assertEqual(len(rec), rec_bytes)

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "wsp_trace_r0.bin"
            tp.write_bytes(hdr + rec)
            info = pf.inspect_trace(tp)
            self.assertEqual(info["total_records"], 1)
            self.assertEqual(info["unique_tokens"], 1)
            self.assertEqual(info["decode_records"], 1)
            recs = list(pf.iter_trace_records(tp, decode_x=True, as_numpy=False))
            self.assertEqual(len(recs), 1)
            r0 = recs[0]
            self.assertEqual(r0["layer_idx"], 1)
            self.assertEqual(r0["token_pos"], 42)
            self.assertEqual(r0["token_id"], 999)
            self.assertAlmostEqual(r0["x_moe_in"][0], 1.0)
            self.assertAlmostEqual(r0["x_moe_in"][1], 2.0)
            self.assertAlmostEqual(r0["router_logits"][2], 2.0)
            col = pf.load_layer_trace(tp, layer=1, phase="decode", as_numpy=False)
            self.assertEqual(col["count"], 1)
            self.assertEqual(col["token_id"], [999])
            self.assertEqual(pf.load_layer_trace(tp, layer=2, as_numpy=False)["count"], 0)

        # Verify default production record byte sizes match wsp.zig
        prod_hdr = pf.TraceHeader(1, 1, 5120, 384, 6, 40, (1 << 40) - 1, 11848)
        self.assertEqual(prod_hdr.logits_off + 384 * 4, 11848)
        prod_hdr_nl = pf.TraceHeader(1, 0, 5120, 384, 6, 40, (1 << 40) - 1, 10312)
        self.assertEqual(prod_hdr_nl.logits_off, 10312)


if __name__ == "__main__":
    unittest.main()
