import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_mtp_t2 as collect
import export_mtp_t2 as exporter
from markov import Correction, HEAD, math_setup, rollout, scores, stock, tensor_digest
from replay_draft import parity
from train_mtp_t2 import fit, loss


class Calibration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        torch.set_num_threads(2)
        math_setup()
        self.head = torch.randn(24, 8).half()
        self.emb = torch.randn(24, 8).bfloat16()

    def test_tp2_scores_and_autoregressive_chain(self):
        base = torch.randn(2, 5, 24)
        tokens = torch.randint(0, 24, (2, 6))
        # Independent scalar dots with exactly representable operands, then rank-local argmax.
        self.head = (self.head * 4).round() / 4
        self.emb = (self.emb * 4).round() / 4
        model = Correction(self.head, 2)
        torch.testing.assert_close(model.merged(), self.head, rtol=0, atol=0)
        result = model(base, tokens, self.emb)
        for j in range(2):
            last = int(tokens[j, 0])
            picks = []
            for t in range(5):
                def reconstructed(prev):
                    halves = []
                    for rank in range(2):
                        idx = slice(rank * 12, (rank + 1) * 12)
                        dots = (self.head[idx].double() * self.emb[prev].half().double()).sum(-1)
                        halves.append(dots.half().float() + base[j, t, idx])
                    return torch.cat(halves)
                self.assertEqual(parity(result[j, t], reconstructed(int(tokens[j, t]))), 0.)
                last = int(reconstructed(last).argmax())
                picks.append(last)
            self.assertEqual(rollout(base[j], tokens[j], self.head, self.emb).tolist(), picks)

    def test_alignment_and_supervision(self):
        row = {"input_ids": list(range(22)), "loss_start": 3,
               "loss_mask": [0] * 3 + [1] * 6 + [0] * 5 + [1] * 8}
        self.assertEqual(collect.anchors(row, 10), [2, 3, 13, 14, 15, 16])
        self.assertEqual(collect.anchors(row, 2), [2, 16])
        self.assertEqual(collect.anchors({**row, "loss_mask": [0] * 22}, 8), [])
        self.assertEqual(collect.anchors({**row, "kind": "ret"}, 8), [])

    def test_kl_tail_matches_explicit_grouped_kl(self):
        z = torch.tensor([[[1., -.2, .5, -1.]]], requires_grad=True)
        teacher = torch.tensor([[[.3, .7, .4, -.1]]])
        top = torch.tensor([[[1, 2]]])
        got = loss(z, torch.tensor([[2]]), top, teacher.gather(-1, top), teacher.logsumexp(-1), .25)
        def bins(x):
            p = x.double().softmax(-1)[0, 0]
            return torch.stack([p[1], p[2], p[0] + p[3]])
        p, q = bins(teacher), bins(z)
        expected = .75 * (p * (p / q).log()).sum() - .25 * z.double().log_softmax(-1)[0, 0, 2]
        self.assertLess(abs(got.item() - expected.item()), 2e-7)
        got.backward()
        self.assertTrue(z.grad.isfinite().all())

    def test_gradient_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {}
            for split in ("train", "val"):
                folder = root / split
                folder.mkdir()
                frames = []
                for i in range(4):
                    tokens = torch.tensor([1, 2, 1, 2, 1, 2], dtype=torch.int32)
                    base = torch.zeros(5, 24)
                    teacher = torch.zeros_like(base).scatter_(1, tokens[1:].long()[:, None], 6.)
                    values, ids = teacher.topk(4)
                    name = f"{i}.safetensors"
                    save_file({"base": base, "tokens": tokens, "top_ids": ids,
                               "top_logits": values, "teacher_argmax": teacher.argmax(-1),
                               "logsumexp": teacher.logsumexp(-1)}, folder / name)
                    frames.append({"file": name, "group": split, "row": f"{split}-{i}"})
                data[split] = {"schema": "dspark-t2-replay-v1", "head_sha256": tensor_digest(self.head),
                               "embed_sha256": tensor_digest(self.emb), "depth": 2, "scale": 2.,
                               "adapter_sha256": "a" * 64, "score_max_abs": 0., "frames": frames}
                (folder / "manifest.json").write_text(json.dumps(data[split]))
            args = argparse.Namespace(train=root / "train", val=root / "val", out=root / "fit",
                                      batch_size=4, lr=.04, rank=4, epochs=16, seed=3,
                                      ce_weight=.5, device="cpu")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                fit(args, self.head, self.emb)
            metrics = [json.loads(line) for line in buf.getvalue().splitlines()]
            self.assertLess(metrics[1]["loss"], metrics[0]["loss"])
            self.assertLess(metrics[-1]["loss"], .4 * metrics[0]["loss"])
            self.assertGreater(metrics[-1]["mean_matching_prefix"], metrics[0]["mean_matching_prefix"])
            best = args.out / "best.safetensors"
            out = root / "overlay.safetensors"
            sha = exporter.export(best, out, tuple(self.head.shape))
            self.assertEqual(sha, exporter.export(best, root / "second.safetensors", tuple(self.head.shape)))
            merged = load_file(best)["merged"]
            self.assertTrue(torch.equal(merged, exporter.verified(out, sha, tuple(self.head.shape))))
            before = rollout(base, tokens, merged, self.emb)
            after = rollout(base, tokens, load_file(out)[HEAD], self.emb)
            self.assertTrue(torch.equal(before, after))
            with self.assertRaisesRegex(ValueError, "FP16"):
                exporter.verified(out, sha, (8, 24))
            with out.open("r+b") as f:
                f.seek(-1, 2)
                byte = f.read(1)[0]
                f.seek(-1, 2)
                f.write(bytes([byte ^ 1]))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                exporter.verified(out, sha, tuple(self.head.shape))
            data["val"]["frames"][0]["group"] = "train"
            (args.val / "manifest.json").write_text(json.dumps(data["val"]))
            with self.assertRaisesRegex(ValueError, "overlap"):
                fit(args, self.head, self.emb)
            print(f"toy held-out loss {metrics[0]['loss']:.6f} -> {metrics[-1]['loss']:.6f}, "
                  f"matching prefix {metrics[0]['mean_matching_prefix']} -> "
                  f"{metrics[-1]['mean_matching_prefix']}, reload max_abs_diff=0")


    def test_masked_v2_modes(self):
        from train_mtp_t2 import frame
        from extract_head_fp16 import extract, read_head
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vocab, features = 24, 64
            head = torch.eye(vocab, features).half()
            embed = torch.eye(vocab, features).bfloat16()
            shared = torch.eye(vocab).half()
            save_file({"lm_head.weight": shared.bfloat16()}, root / "hf")
            cache = root / "frozen"
            sha = extract(root / "hf", cache, shared.shape)
            self.assertEqual(sha, tensor_digest(shared))
            self.assertTrue(torch.equal(read_head(cache, shared.shape), shared))
            for split in ("train", "val"):
                folder = root / split
                folder.mkdir()
                frames = []
                for i, length in enumerate((2, 4, 3, 5)):
                    tokens = torch.tensor([1, 2, 1, 2, 1, 2]).roll(i % 2)
                    hidden = (torch.eye(vocab)[tokens[:-1]] + torch.randn(5, vocab) * .03).bfloat16()
                    teacher = torch.zeros(5, vocab).scatter_(1, tokens[1:, None], 6.)
                    values, ids = teacher.topk(4)
                    mask = torch.arange(5) < length
                    # Invalid suffixes intentionally contain values that cannot be indexed or trained on.
                    tokens[length + 1:] = -1
                    ids[~mask] = -1
                    values[~mask] = torch.nan
                    hidden[~mask] = torch.nan
                    name = f"{i}.safetensors"
                    tensors = {"tokens": tokens, "top_ids": ids, "top_logits": values,
                               "logsumexp": teacher.logsumexp(-1), "teacher_argmax": teacher.argmax(-1),
                               "h_draft_final": hidden, "valid_slots": mask}
                    if i % 2:
                        tensors["base"] = hidden.float()
                    save_file(tensors, folder / name)
                    frames.append({"file": name, "group": split, "valid_slots": length})
                manifest = {"schema": "dspark-t2-replay-v2", "head_sha256": tensor_digest(head),
                            "embed_sha256": tensor_digest(embed), "shared_head_sha256": sha,
                            "depth": 2, "scale": 2., "source": "spark-tp2", "loop_digest": "a" * 16,
                            "tfq3_digest": "b" * 16, "cd_ref": 0, "cd_space": 0, "cd_omega": 0.,
                            "cd_margin": 0., "frames": frames}
                (folder / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "valid_slots"):
                frame(folder, {**frames[0], "valid_slots": 5}, manifest["schema"], vocab, vocab)
            for mode, rank in (("markov", 8), ("markov", 64), ("adapter", 128), ("joint", 128)):
                with self.subTest(mode=mode, rank=rank):
                    directory = root / f"{mode}-{rank}"
                    args = argparse.Namespace(train=root / "train", val=root / "val", out=directory,
                                              mode=mode, rank=rank, markov_rank=8, vocab_chunk=7, batch_size=4,
                                              lr=.035, epochs=20, seed=3, ce_weight=.5, device="cpu")
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        fit(args, head, embed, shared)
                    metrics = [json.loads(s) for s in buf.getvalue().splitlines()]
                    init, final = metrics[0], metrics[-1]
                    self.assertLess(final["loss"], init["loss"])
                    self.assertEqual(final["valid_slots"], 14)
                    self.assertEqual(final["mean_matching_prefix"], 3.5)
                    self.assertGreater(final["mean_matching_prefix"], init["mean_matching_prefix"])
                    print(f"{mode}/{rank} held-out loss {init['loss']:.5f} -> {final['loss']:.5f}, "
                          f"tau {init['mean_matching_prefix']} -> {final['mean_matching_prefix']}")
                    ck = directory / "best.safetensors"
                    out = directory / "deployed"
                    mk = directory / "table" if mode == "joint" else None
                    result = exporter.export(ck, out, tuple(head.shape), mode=mode, markov_output=mk, width=vocab)
                    for path, digest in (result if mode == "joint" else {out: result}).items():
                        native = exporter.verified(path, digest, tuple(head.shape), vocab)
                        fitted = load_file(ck)
                        if isinstance(native, dict):
                            self.assertTrue(torch.equal(native[exporter.DOWN], fitted["down"]))
                            self.assertTrue(torch.equal(native[exporter.UP], fitted["up"]))
                            self.assertEqual(digest, exporter.export(ck, directory / "repeat",
                                             tuple(head.shape), mode="adapter", width=vocab))
                        else:
                            self.assertTrue(torch.equal(native, fitted["merged"]))

    def test_chunked_frozen_head_gradient(self):
        from train_mtp_t2 import FrozenProjection, Residual
        x = torch.randn(2, 5, 13, requires_grad=True)
        w = torch.randn(27, 13).half()
        upstream = torch.randn(2, 5, 27)
        out = FrozenProjection.apply(x, w, 7)
        torch.testing.assert_close(out, x @ w.float().T)
        out.backward(upstream)
        torch.testing.assert_close(x.grad, upstream @ w.float(), atol=2e-6, rtol=2e-5)
        h = x.detach().bfloat16()
        self.assertTrue(torch.equal(Residual(13, 128, "cpu")(h), h.float()))


class Integration(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MTP_TEST_TRAINER"), "needs the r29 MLX trainer and its CPU test dependencies")
    def test_r29_forward_and_teacher_alignment(self):
        import mlx.core as mx
        trainer = Path(os.environ["MTP_TEST_TRAINER"])
        sys.path[:0] = [str(trainer / "src"), str(trainer / "tests"), str(trainer / "tools")]
        import test_loop as fixture
        from exl3_mlx import loop
        # The trainer's actual mHC, attention and MoE on its tiny seeded block weights.
        with mx.stream(mx.cpu), patch.object(fixture, "LAYERS", (21, 37, 38, 39)):
            m = fixture._model(core=(21, 22), mode="stem")
            for i, w in m.weights.items():
                w.layer = i
            from test_loop_stem import _open
            import numpy as np
            m.set_loop(_open(m.new_loop(), np.random.default_rng(42)))
            row, = fixture._rows(n=1, s=(18,))
            q = 6
            _, t = next(collect.capture(m, row, 2., [q], 8))
            # Independently observe the preceding layers' OUTPUTS on the final visit.
            outputs = {}
            class RecordOutput(loop.Layer):
                def forward(self, *args, **kwargs):
                    hs, weights, saved = super().forward(*args, **kwargs)
                    outputs[self.W.layer] = hs[0]
                    return hs, weights, saved

            with patch.object(loop, "Layer", RecordOutput):
                h, pre, _, _ = m.forward(row, {i: {} for i in m.layers}, 2., keep=False)
            x = loop.final_collapse(h, pre, m.norm, m.cfg["rms_norm_eps"])[q:q + 5]
            logits = loop._logits(x, m.head)
            expected = mx.take_along_axis(logits, t["top_ids"], axis=-1)
            self.assertTrue(mx.array_equal(t["top_logits"], expected).item())
            self.assertEqual(t["teacher_argmax"].tolist(), mx.argmax(logits, axis=-1).tolist())
            self.assertTrue(mx.array_equal(h[q:q + 5], t["h_final"]).item())
            self.assertTrue(mx.array_equal(pre[q:q + 5], t["pre_final"]).item())
            self.assertEqual(t["tokens"].tolist(), row["input_ids"][q:q + 6])
            taps = [outputs[i][:q].astype(mx.float32).mean(axis=1).astype(mx.bfloat16)
                    for i in (21, 37, 38)]
            self.assertTrue(mx.array_equal(t["taps"], mx.concatenate(taps, axis=-1)).item())

    @unittest.skipUnless(os.getenv("MTP_TEST_STOCK") and os.getenv("MTP_TEST_ENGINE"),
                         "needs stock EXL3 Markov tables and CUDA reference kernels")
    def test_native_bias_and_trained_export(self):
        sys.path.insert(0, str(Path(os.environ["MTP_TEST_ENGINE"]) / "src"))
        from tensorfold.families.deepseek_v41.cuda import markov as native
        from types import SimpleNamespace
        math_setup()
        torch.manual_seed(3)
        head, emb = (t.cuda() for t in stock(os.environ["MTP_TEST_STOCK"]))
        model = Correction(head, 8)
        prev = torch.tensor([14, 201, 35877, 12, 72903], device="cuda")
        base = torch.linspace(-1, 1, len(head), device="cuda").repeat(len(prev), 1)
        def ref(w):
            parts = []
            for rank in range(2):
                state = SimpleNamespace(markov_head=w, markov_embed=emb)
                m = native.Markov(SimpleNamespace(w=SimpleNamespace(dspark=state, world=2, rank=rank),
                                                  cfg=SimpleNamespace(vocab=len(w))), rows=0)
                bias = torch.empty((len(prev), m.cols), dtype=torch.float16, device="cuda")
                m.bias(prev, 1, m.none, bias, m.cols, len(prev))
                parts.append(bias)
            return base + torch.cat(parts, 1).float()
        self.assertEqual(parity(scores(base, prev, head, emb), ref(head)), 0.)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.005)
        z = scores(base, prev, model.merged(), emb)
        objective = torch.nn.functional.cross_entropy(z, prev.roll(-1))
        objective.backward()
        optimizer.step()
        candidate = model.merged().detach().cpu()
        self.assertFalse(torch.equal(candidate, head.cpu()))
        with tempfile.TemporaryDirectory() as folder:
            ck, out = Path(folder) / "best", Path(folder) / "override.safetensors"
            save_file({"merged": candidate}, ck, metadata={"format": "dspark-t2-fit-v1",
                      "payload_sha256": tensor_digest(candidate)})
            sha = exporter.export(ck, out)
            back = exporter.verified(out, sha).cuda()
        self.assertEqual(parity(scores(base, prev, back, emb), ref(back)), 0.)
        # Four independently ordered streams cross the inference dot's 16-row launch limit.
        batch_ids = torch.stack([prev.roll(i) for i in range(4)])
        batch_base = base.repeat(4, 1, 1)
        together = scores(batch_base, batch_ids, back, emb)
        for i in range(4):
            self.assertEqual(parity(together[i], scores(base, batch_ids[i], back, emb)), 0.)
        print(f"stock and fitted FP16 tables, 2 x {len(prev) * len(head)} scores, max_abs_diff=0")


if __name__ == "__main__":
    unittest.main()
