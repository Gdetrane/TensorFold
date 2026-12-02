#!/usr/bin/env python3
"""Unit tests for scripts/wsp/patch_format.py (pure stdlib + optional numpy)."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import patch_format as pf


class PatchFormatTest(unittest.TestCase):
    def setUp(self) -> None:
        self.shape = pf.ModelShape(layers=2, hidden=256, experts=4, hc=4, world=2)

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
        b.add_tfpw_mat_replace(0, rank=0, expert=2, mat="down", scales_f16=[1.5, 2.0], words_u32=[0x12345678, 0x9ABCDEF0])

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

    def test_rejects_nan_and_trailing_bytes(self) -> None:
        b = pf.WspPatchBuilder(self.shape)
        with self.assertRaises(ValueError):
            b.add_router_bias(0, [float("nan"), 0.0, 0.0, 0.0])
        b.add_router_bias(0, [0.0, 0.0, 0.0, 0.0])
        raw = b.to_bytes()
        with self.assertRaises(ValueError):
            pf.read_patch_bytes(raw + b"\x00", shape=self.shape)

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
