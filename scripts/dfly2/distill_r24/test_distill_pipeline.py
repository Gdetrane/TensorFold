"""Unit & integration tests for the DFly2 r24-30L-asym distillation pipeline.

Run with:
    python3 -m unittest discover -s scripts/dfly2/distill_r24 -v
"""
from __future__ import annotations

import http.server
import json
import socketserver
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import torch

DISTILL_DIR = Path(__file__).resolve().parent
DFLY2_DIR = DISTILL_DIR.parent
for _p in (str(DISTILL_DIR), str(DFLY2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from __init__ import (  # noqa: E402
    DEFAULT_FIXTURE_ROOT,
    DEFAULT_MODEL_DIR,
    DEFAULT_TARGET_DIR,
    DEFAULT_TOKENIZER_DIR,
    HC_ATTN_ALL_KEYS,
    HC_ATTN_PREFIX,
    HC_PREFIX,
)
from collect_r24_traces import (  # noqa: E402
    LocalTokenizer,
    build_prompt_suite,
    collect_openai_traces,
    convert_fixtures_to_dataset,
    extract_draft_windows,
    load_key_file,
    load_trace_dataset,
    save_trace_dataset,
    validate_local_endpoint_url,
)
from distill_hc import (  # noqa: E402
    HiddenCorrectionModule,
    distill_hidden_correction,
    save_distill_checkpoint,
)
from export_to_dfly2 import (  # noqa: E402
    _tensor_raw_bytes,
    export_checkpoint,
    write_safetensors_shard,
)


def _make_synthetic_weights(
    *,
    d: int = 32,
    inter: int = 32,
    n_heads: int = 4,
    head_dim: int = 16,
    q_lora: int = 16,
    o_groups: int = 2,
    o_lora: int = 8,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16
    p = HC_PREFIX
    a = HC_ATTN_PREFIX
    heads_per_group = n_heads // o_groups
    return {
        "model.final_norm.weight": torch.ones(d, dtype=bf),
        p + "hidden_norm.weight": torch.ones(d, dtype=bf),
        p + "embed_norm.weight": torch.ones(d, dtype=bf),
        p + "gate_proj.weight": (torch.randn(inter, 2 * d, generator=gen) * 0.05).to(bf),
        p + "up_proj.weight": (torch.randn(inter, 2 * d, generator=gen) * 0.05).to(bf),
        p + "down_proj.weight": (torch.randn(d, inter, generator=gen) * 0.05).to(bf),
        a + "q_in.weight": (torch.randn(q_lora, 2 * d, generator=gen) * 0.05).to(bf),
        a + "q_norm.weight": torch.ones(q_lora, dtype=bf),
        a + "wq_b.weight": (torch.randn(n_heads * head_dim, q_lora, generator=gen) * 0.05).to(bf),
        a + "kv_in.weight": (torch.randn(head_dim, 2 * d, generator=gen) * 0.05).to(bf),
        a + "kv_norm.weight": torch.ones(head_dim, dtype=bf),
        a + "wo_a.weight": (torch.randn(o_groups * o_lora, heads_per_group * head_dim, generator=gen) * 0.05).to(bf),
        a + "wo_b.weight": (torch.randn(d, o_groups * o_lora, generator=gen) * 0.05).to(bf),
        a + "block_gate.weight": (torch.randn(n_heads, 2 * d, generator=gen) * 0.05).to(bf),
        a + "attn_sink": torch.zeros(n_heads, dtype=torch.float32),
        a + "block_sink": torch.zeros(n_heads, dtype=torch.float32),
        a + "block_rel_bias": torch.zeros(n_heads, 16, dtype=torch.float32),
        a + "block_gate_bias": torch.zeros(n_heads, 16, dtype=torch.float32),
    }


def _write_synthetic_hf_checkpoint(root: Path, weights: dict[str, torch.Tensor]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    # Two shards: shard 1 = frozen backbone dummy tensor; shard 2 = HC + final_norm.
    shard1_name = "model-00001-of-00002.safetensors"
    shard2_name = "model-00002-of-00002.safetensors"
    dummy_bb = torch.zeros((4, 4), dtype=torch.bfloat16)
    s1_bytes = write_safetensors_shard(
        root / shard1_name, [("model.layers.0.attn_norm.weight", "BF16", (4, 4), _tensor_raw_bytes(dummy_bb))]
    )
    records = []
    weight_map = {"model.layers.0.attn_norm.weight": shard1_name}
    for k in sorted(weights):
        t = weights[k]
        dtype_str = "F32" if t.dtype == torch.float32 else "BF16"
        records.append((k, dtype_str, tuple(t.shape), _tensor_raw_bytes(t)))
        weight_map[k] = shard2_name
    s2_bytes = write_safetensors_shard(root / shard2_name, records)
    index = {"metadata": {"total_size": s1_bytes + s2_bytes}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v41",
                "dfly_config": {
                    "block_size": 6,
                    "attentive_correction": {"block_mode": "gated"},
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return root


def _make_synthetic_dataset(
    *,
    batch: int = 3,
    d: int = 32,
    head_dim: int = 16,
    vocab: int = 64,
    length: int = 12,
    seed: int = 123,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    bf = torch.bfloat16
    embed = (torch.randn(vocab, d, generator=gen) * 0.5).to(bf)
    head = (torch.randn(vocab, d, generator=gen) * 0.5).to(bf)
    anchor_ids = torch.randint(0, vocab, (batch,), generator=gen)
    anchor_pos = torch.full((batch,), length, dtype=torch.int64)
    final_norm = torch.randn(batch, 6, d, generator=gen).to(bf)
    rings = torch.randn(3, batch, length, head_dim, generator=gen).to(bf)
    plane = torch.randn(batch, length, head_dim, generator=gen).to(bf)
    indices = torch.empty((3, batch, 0), dtype=torch.int64)
    target_tokens = torch.randint(0, vocab, (batch, 5), generator=gen)
    ds = {
        "kind": "fixture_samples",
        "samples": [
            {
                "case": "syn_B3_L12",
                "has_hidden_state": True,
                "has_target_tokens": True,
                "anchor_ids": anchor_ids,
                "anchor_pos": anchor_pos,
                "final_norm": final_norm,
                "rings": rings,
                "plane": plane,
                "indices": indices,
                "draft_tokens": target_tokens.clone(),
                "target_tokens": target_tokens,
            }
        ],
    }
    return ds, embed, head


class DistillPipelineUnitTests(unittest.TestCase):
    def test_endpoint_url_safety_blocks_paid_apis(self):
        self.assertEqual(validate_local_endpoint_url("http://127.0.0.1:8890/"), "http://127.0.0.1:8890")
        self.assertEqual(validate_local_endpoint_url("http://localhost:8890"), "http://localhost:8890")
        self.assertEqual(
            validate_local_endpoint_url("http://192.168.100.11:8890", allow_lan=True),
            "http://192.168.100.11:8890",
        )
        for bad in (
            "https://api.deepseek.com",
            "https://api.openai.com/v1",
            "https://api.anthropic.com",
            "http://8.8.8.8:8890",
            "http://192.168.100.11:8890",  # blocked without allow_lan=True
        ):
            with self.assertRaises(ValueError, msg=f"should block {bad}"):
                validate_local_endpoint_url(bad)

    def test_collect_openai_traces_mock_server_and_windows(self):
        seen_requests: list[dict] = []
        seen_auth: list[str] = []

        class MockHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "r24-30L-asym"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_requests.append(payload)
                seen_auth.append(self.headers.get("Authorization", ""))
                body = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "alpha beta gamma delta epsilon zeta eta theta",
                                }
                            }
                        ]
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        with socketserver.TCPServer(("127.0.0.1", 0), MockHandler) as srv:
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    key_file = tmp_path / "local.key"
                    key_file.write_text("LOCAL_TEST_KEY=secret-local-token\n", encoding="utf-8")
                    api_key = load_key_file(key_file)
                    self.assertEqual(api_key, "secret-local-token")

                    # Simple deterministic whitespace tokenizer for unit test.
                    vocab: dict[str, int] = {}

                    def fake_encode(text: str) -> list[int]:
                        return [vocab.setdefault(tok, len(vocab) + 1) for tok in text.split()]

                    prompts = build_prompt_suite(long_context_repeats=2)[:2]
                    dataset = collect_openai_traces(
                        url=f"http://127.0.0.1:{port}",
                        prompts=prompts,
                        tokenizer=fake_encode,
                        api_key=api_key,
                        temperature=0.0,
                        max_tokens=32,
                    )
                    self.assertEqual(dataset["model"], "r24-30L-asym")
                    self.assertEqual(len(dataset["traces"]), 2)
                    self.assertTrue(all(a == "Bearer secret-local-token" for a in seen_auth))
                    self.assertTrue(all("logprobs" not in req for req in seen_requests))
                    self.assertGreater(len(dataset["windows"]), 0)

                    jsonl_p, pt_p = save_trace_dataset(dataset, tmp_path / "out")
                    loaded_pt = load_trace_dataset(pt_p)
                    loaded_jsonl = load_trace_dataset(jsonl_p)
                    self.assertEqual(
                        loaded_pt["samples"][0]["target_tokens"].shape,
                        loaded_jsonl["samples"][0]["target_tokens"].shape,
                    )
                    self.assertEqual(loaded_pt["samples"][0]["target_tokens"].shape[1], 5)
            finally:
                srv.shutdown()

        windows = extract_draft_windows([10, 11], [20, 21, 22, 23, 24, 25], block_size=6)
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0], {"anchor_id": 11, "anchor_pos": 1, "target_tokens": [20, 21, 22, 23, 24]})
        self.assertEqual(windows[1], {"anchor_id": 20, "anchor_pos": 2, "target_tokens": [21, 22, 23, 24, 25]})

    def test_fixture_conversion_synthetic_roundtrip(self):
        from dump_fixtures import write_fixture

        ds, _, _ = _make_synthetic_dataset()
        s = ds["samples"][0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fixtures"
            tensors = {
                "anchor_ids": s["anchor_ids"],
                "anchor_pos": s["anchor_pos"],
                "final_norm": s["final_norm"],
                "rings": s["rings"],
                "plane": s["plane"],
                "indices": s["indices"],
                "draft_tokens": s["draft_tokens"],
                "target_tokens": s["target_tokens"],
            }
            for slot in range(5):
                tensors[f"corr_step_{slot}_out"] = s["final_norm"][:, slot + 1]
            write_fixture(root / "B3_L12", tensors)
            converted = convert_fixtures_to_dataset(root)
            self.assertEqual(len(converted["samples"]), 1)
            item = converted["samples"][0]
            self.assertTrue(item["has_target_tokens"])
            self.assertEqual(tuple(item["teacher_corr_out"].shape), (3, 5, 32))
            self.assertTrue(torch.equal(item["target_tokens"], s["target_tokens"]))

    def test_align_mode_lora_and_full_loss_decreases(self):
        weights = _make_synthetic_weights()
        ds, embed, head = _make_synthetic_dataset()
        for adapter in ("lora", "full"):
            res = distill_hidden_correction(
                weights,
                embed,
                head,
                ds,
                mode="align",
                adapter=adapter,
                lora_rank=8,
                lora_alpha=16.0,
                steps=15,
                lr=5e-3,
                warmup_steps=2,
                ce_weight=1.0,
                kl_weight=0.5,
                kl_topk=16,
                device="cpu",
                dtype="fp32",
                log_every=0,
            )
            m = res["checkpoint"]["metrics"]
            self.assertLess(m["final_loss"], m["initial_loss"], f"align/{adapter} loss did not decrease")
            self.assertGreaterEqual(m["eval_after"]["top1_target"], m["eval_before"]["top1_target"])

    def test_mlp_only_and_parallel_1pass_loss_decreases(self):
        weights = _make_synthetic_weights()
        ds, embed, head = _make_synthetic_dataset()
        for mode in ("mlp-only", "parallel-1pass"):
            res = distill_hidden_correction(
                weights,
                embed,
                head,
                ds,
                mode=mode,
                adapter="lora",
                lora_rank=8,
                lora_alpha=16.0,
                mlp_residual_boost=True,
                steps=20,
                lr=8e-3,
                warmup_steps=2,
                ce_weight=1.0,
                kl_weight=0.5,
                kl_topk=16,
                hidden_weight=1.0,
                device="cpu",
                dtype="fp32",
                log_every=0,
            )
            mod = res["module"]
            self.assertTrue(mod.mlp_only)
            self.assertEqual(mod.parallel_1pass, mode == "parallel-1pass")
            self.assertFalse(hasattr(mod, "q_in"))
            m = res["checkpoint"]["metrics"]
            self.assertLess(m["final_loss"], m["initial_loss"], f"{mode} loss did not decrease")

    def test_export_to_dfly2_lora_merge_zero_and_strip(self):
        from inspect_checkpoint import checkpoint as inspect_hf_checkpoint

        weights = _make_synthetic_weights()
        ds, embed, head = _make_synthetic_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_dir = _write_synthetic_hf_checkpoint(tmp_path / "base_hf", weights)

            # 1. Align LoRA export (testing lora_only=True merge path!)
            align_res = distill_hidden_correction(
                weights,
                embed,
                head,
                ds,
                mode="align",
                adapter="lora",
                lora_rank=4,
                lora_alpha=8.0,
                steps=6,
                lr=5e-3,
                device="cpu",
                dtype="fp32",
                log_every=0,
            )
            align_pt = save_distill_checkpoint(align_res["checkpoint"], tmp_path / "align_lora.pt", lora_only=True)
            align_out = tmp_path / "exported_align"
            export_checkpoint(base_model=base_dir, checkpoint_path=align_pt, out_dir=align_out)
            entries = inspect_hf_checkpoint(align_out)
            self.assertEqual(len(entries), len(weights) + 1)

            # Verify LoRA-only merge matches merged_hf_weights()!
            from dfly2_ref import Weights as RefWeights

            exported_w = RefWeights(entries)
            for k, expected in align_res["module"].merged_hf_weights().items():
                torch.testing.assert_close(exported_w[k].float(), expected.float(), atol=1e-2, rtol=1e-2)

            # 2. MLP-only export with --attn-policy zero and --attn-policy strip
            mlp_res = distill_hidden_correction(
                weights,
                embed,
                head,
                ds,
                mode="mlp-only",
                adapter="lora",
                lora_rank=4,
                lora_alpha=8.0,
                mlp_residual_boost=True,
                steps=6,
                lr=5e-3,
                device="cpu",
                dtype="fp32",
                log_every=0,
            )
            mlp_pt = save_distill_checkpoint(mlp_res["checkpoint"], tmp_path / "mlp_lora.pt", lora_only=True)

            zero_out = tmp_path / "exported_mlp_zero"
            info_zero = export_checkpoint(
                base_model=base_dir, checkpoint_path=mlp_pt, out_dir=zero_out, mlp_only_hc=True, attn_policy="zero"
            )
            zero_entries = inspect_hf_checkpoint(zero_out)
            self.assertEqual(len(zero_entries), len(weights) + 1)
            zero_w = RefWeights(zero_entries)
            for attn_key in HC_ATTN_ALL_KEYS:
                self.assertTrue(torch.equal(zero_w[attn_key], torch.zeros_like(zero_w[attn_key])))
            cfg = json.loads((zero_out / "config.json").read_text(encoding="utf-8"))
            self.assertTrue(cfg["dfly_config"]["mlp_only_hc"])
            self.assertIsNone(cfg["dfly_config"]["attentive_correction"])
            self.assertEqual(info_zero["stripped_keys"], [])

            strip_out = tmp_path / "exported_mlp_strip"
            info_strip = export_checkpoint(
                base_model=base_dir, checkpoint_path=mlp_pt, out_dir=strip_out, mlp_only_hc=True, attn_policy="strip"
            )
            strip_entries = inspect_hf_checkpoint(strip_out)
            self.assertEqual(len(strip_entries), len(weights) + 1 - len(HC_ATTN_ALL_KEYS))
            self.assertEqual(len(info_strip["stripped_keys"]), len(HC_ATTN_ALL_KEYS))

    def test_token_only_traces_distill_all_three_modes(self):
        weights = _make_synthetic_weights()
        _, embed, head = _make_synthetic_dataset()
        token_ds = {
            "kind": "token_traces",
            "samples": [
                {
                    "case": "r24_http_traces",
                    "has_hidden_state": False,
                    "has_target_tokens": True,
                    "anchor_ids": torch.tensor([1, 2, 3, 4], dtype=torch.int64),
                    "anchor_pos": torch.tensor([10, 11, 12, 13], dtype=torch.int64),
                    "target_tokens": torch.tensor(
                        [[5, 6, 7, 8, 9], [6, 7, 8, 9, 10], [7, 8, 9, 10, 11], [8, 9, 10, 11, 12]],
                        dtype=torch.int64,
                    ),
                }
            ],
        }
        for mode in ("align", "mlp-only", "parallel-1pass"):
            res = distill_hidden_correction(
                weights,
                embed,
                head,
                token_ds,
                mode=mode,
                adapter="lora",
                lora_rank=4,
                lora_alpha=8.0,
                steps=10,
                lr=5e-3,
                ce_weight=1.0,
                kl_weight=0.5,
                kl_topk=16,
                device="cpu",
                dtype="fp32",
                log_every=0,
            )
            m = res["checkpoint"]["metrics"]
            self.assertLess(m["final_loss"], m["initial_loss"], f"token-only {mode} loss did not decrease")

    @unittest.skipUnless(
        (DEFAULT_TOKENIZER_DIR / "tokenizer.json").is_file(),
        "Local tokenizer.json not present on this host",
    )
    def test_local_tokenizer_roundtrip(self):
        tok = LocalTokenizer(DEFAULT_TOKENIZER_DIR)
        ids = tok.encode("def merge_intervals(a, b): return a + b")
        self.assertGreater(len(ids), 4)
        self.assertGreater(tok.vocab_size, 100000)
        self.assertIn("merge_intervals", tok.decode(ids))


@unittest.skipUnless(
    DEFAULT_MODEL_DIR.is_dir() and DEFAULT_TARGET_DIR.is_dir() and (DEFAULT_FIXTURE_ROOT / "B1_L47").is_dir(),
    "Real DFly2-B6 checkpoint / target / fixtures not present on this host",
)
class RealCheckpointIntegrationTests(unittest.TestCase):
    def test_real_dfly2_ref_parity_distill_export_and_repack_dry_run(self):
        from dfly2_ref import Weights, correction_round, replay_inputs
        from dump_fixtures import load_fixture, target_weights

        w = Weights.draft(DEFAULT_MODEL_DIR)
        target = target_weights(DEFAULT_TARGET_DIR)
        fx_dir = DEFAULT_FIXTURE_ROOT / "B1_L47"
        fx = load_fixture(fx_dir)

        # 1. Step-0 exact parity between HiddenCorrectionModule(align) and dfly2_ref.correction_round.
        args = replay_inputs(w, target, fx)
        ref = correction_round(w, target, *args, logits=False)
        mod_align = HiddenCorrectionModule(w, mode="align", adapter="lora", lora_rank=8, compute_dtype=torch.bfloat16)
        mod_align.eval()
        cand = mod_align.generate(
            fx["final_norm"],
            fx["anchor_ids"],
            target["embed.weight"],
            target["head.weight"],
            cs=args[2],
            ctx=args[3],
            return_logits=False,
        )
        self.assertTrue(
            torch.equal(cand["draft_tokens"], ref["draft_tokens"]),
            f"Step-0 align parity mismatch: {cand['draft_tokens'].tolist()} vs {ref['draft_tokens'].tolist()}",
        )

        # 2. Real mlp-only LoRA distillation on B1_L47 + export + repack_dfly2 dry-run + dfly2_ref replay!
        ds = convert_fixtures_to_dataset(fx_dir)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        res = distill_hidden_correction(
            w,
            target["embed.weight"],
            target["head.weight"],
            ds,
            mode="mlp-only",
            adapter="lora",
            lora_rank=16,
            lora_alpha=32.0,
            steps=12,
            lr=1e-3,
            warmup_steps=2,
            ce_weight=1.0,
            kl_weight=0.5,
            kl_topk=64,
            hidden_weight=1.0,
            device=dev,
            dtype="bf16",
            log_every=0,
        )
        m = res["checkpoint"]["metrics"]
        self.assertLess(m["final_loss"], m["initial_loss"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt_p = save_distill_checkpoint(res["checkpoint"], tmp_path / "b1_mlp_only.pt")
            exported_dir = tmp_path / "dfly2_exported"
            info = export_checkpoint(
                base_model=DEFAULT_MODEL_DIR,
                checkpoint_path=ckpt_p,
                out_dir=exported_dir,
                mlp_only_hc=True,
                attn_policy="zero",
                shard_mode="symlink",
                verify_repack=True,
            )
            self.assertTrue(info["verified_repack"])

            # Verify dfly2_ref.correction_round on exported HF checkpoint matches trained module on CPU!
            exported_w = Weights.draft(exported_dir)
            ref_exported = correction_round(exported_w, target, *args, logits=False)
            trained_cpu = res["module"].to("cpu").eval()
            # Re-evaluate trained module in exact BF16 merged form via dfly2_ref parity check.
            self.assertEqual(ref_exported["draft_tokens"].shape, (1, 5))
            self.assertTrue(torch.isfinite(ref_exported["corr_step_0_out"]).all())
            expected_tokens = trained_cpu.generate(
                fx["final_norm"],
                fx["anchor_ids"],
                target["embed.weight"],
                target["head.weight"],
                return_logits=False,
            )["draft_tokens"]
            self.assertTrue(
                torch.equal(ref_exported["draft_tokens"], expected_tokens),
                f"Exported dfly2_ref mismatch: {ref_exported['draft_tokens'].tolist()} vs {expected_tokens.tolist()}",
            )


if __name__ == "__main__":
    unittest.main()
