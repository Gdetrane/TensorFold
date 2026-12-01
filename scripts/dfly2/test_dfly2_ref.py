"""Local CPU parity checks. Run from the repo with unittest discover -s scripts/dfly2."""
import math
import unittest

import torch
import torch.nn.functional as F

from dfly2_ref import BF, Weights, context_keys, gated_read, mxfp4, norm, rope_cs, rotate, route
from inspect_checkpoint import DEFAULT_MODEL


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(230612)
        torch.set_num_threads(6)

    def test_mxfp4_codes_and_scale_edges(self):
        packed = torch.arange(256).byte().reshape(2, 128)
        scales = torch.tensor([0, 120, 126, 127, 128, 129, 200, 255]).byte().repeat(2, 1)
        values = [0., .5, 1., 1.5, 2., 3., 4., 6.]
        truth = torch.empty(2, 256)
        for i in range(2):
            for j in range(256):
                byte = int(packed[i, j // 2])
                code = (byte >> ((j % 2) * 4)) & 15
                s = int(scales[i, j // 32])
                v = math.ldexp(values[code % 8], s - 127)
                truth[i, j] = math.nan if s == 255 else (-v if code & 8 else v)
        actual = mxfp4(packed.view(torch.int8), scales)
        torch.testing.assert_close(actual, truth, rtol=0, atol=0, equal_nan=True)
        self.assertTrue(torch.equal(actual.signbit()[truth == 0], truth.signbit()[truth == 0]))

    def test_rope_tail_order_and_inverse(self):
        x = torch.randn(4, 3, 512)
        cs = rope_cs(torch.tensor([0, 1, 65536, 999999]))
        z = torch.view_as_complex(x[..., 448:].reshape(4, 3, 32, 2))
        phase = torch.complex(*cs).unsqueeze(1)
        for inverse in (False, True):
            out = rotate(x, cs, inverse)
            self.assertTrue(torch.equal(out[..., :448], x[..., :448]))
            expected = torch.view_as_real(z * (phase.conj() if inverse else phase)).flatten(-2)
            torch.testing.assert_close(out[..., 448:], expected)

    def test_two_planes_and_empty_context(self):
        plane = torch.arange(8).view(1, 4, 2)
        ring = plane + 100
        keys, valid = context_keys(ring, plane, torch.tensor([[2, -1, 3]]), torch.tensor([3]))
        self.assertEqual(valid.tolist(), [[True, False, False, False, True, True, True]])
        self.assertTrue(torch.equal(keys[0, 0], plane[0, 2]))
        _, valid = context_keys(ring, plane[:, :0], torch.tensor([[-1]]), torch.tensor([0]))
        self.assertFalse(valid.any())

    def test_bias_selects_but_does_not_scale(self):
        x = torch.ones(1, 4).bfloat16()
        bias = torch.tensor([0., 0., 0., 10.])
        idx, weights = route(x, torch.eye(4), bias)
        self.assertIn(3, idx[0])
        self.assertTrue((weights == .5).all())

    def test_five_gated_steps_against_vectorized_six_slot_read(self):
        q, keys = torch.randn(2, 6, 4, 32).to(BF), torch.randn(2, 6, 32).to(BF)
        ctx, gate = torch.randn_like(q), torch.randn(2, 6, 4)
        rel, bias, sink = torch.randn(4, 16), torch.randn(4, 16), torch.randn(4)
        alive = torch.tensor([True, False])
        dist = torch.arange(6)[:, None] - torch.arange(6)
        scores = torch.einsum("bshd,bkd->bhsk", q.float(), keys.float()) / math.sqrt(32)
        scores += rel[:, dist.clamp_min(0)]
        scores.masked_fill_(dist < 0, -torch.inf)
        probs = torch.cat((scores, sink.view(1, 4, 1, 1).expand(2, 4, 6, 1)), -1).softmax(-1)
        reads = torch.einsum("bhsk,bkd->bshd", probs[..., :-1], keys.float())
        gates = (gate + bias[:, :6].T).tanh()
        expected = (torch.where(alive[:, None, None, None], ctx.float(), 0.) +
                    gates.unsqueeze(-1) * reads).to(BF)
        for s in range(1, 6):
            out = gated_read(q[:, s], keys, ctx[:, s], alive, rel, sink, gate[:, s], bias, s)
            self.assertTrue(torch.equal(out, expected[:, s]))

    def test_correction_split_at_full_width(self):
        w = Weights.draft(DEFAULT_MODEL)
        p = "model.hidden_correction."
        h, e = (norm(torch.randn(4, 5120).to(BF), w[p + k + "_norm.weight"])
                for k in ("hidden", "embed"))
        for name in ("gate_proj", "up_proj", "attention.q_in", "attention.kv_in",
                     "attention.block_gate"):
            matrix = w[p + name + ".weight"]
            # FP64 certifies the algebra on real weights. BF16 rounding each
            # partial before summation can lose bits, especially on cancellation.
            def evaluate(dtype):
                a, b = matrix.to(dtype).chunk(2, -1)
                he = torch.cat((h, e), -1).to(dtype)
                return (F.linear(he, matrix.to(dtype)),
                        F.linear(h.to(dtype), a) + F.linear(e.to(dtype), b))
            full, split = evaluate(torch.float64)
            torch.testing.assert_close(split, full, atol=1e-12, rtol=1e-13)
            self.assertTrue(torch.equal(full.to(BF), split.to(BF)))
            full, split = evaluate(torch.float32)
            error = (full - split).abs().max().item()
            self.assertLess(error, torch.finfo(BF).eps * full.abs().max())
            full_bf, partial_bf = evaluate(BF)
            print(f"{name} fp32 split max_abs={error:.8g}, prematurely rounded BF16 "
                  f"max_abs={(full_bf-partial_bf).abs().max().item():.8g}")


class JoinedWeights:
    """Decode B1 bank addresses with inverse indexing, independently of the pack writer."""
    def __init__(self, path):
        from inspect_checkpoint import shard_entries
        self.ranks = [Weights(shard_entries(path / f"rank{i}.safetensors")) for i in range(2)]

    def __getitem__(self, name):
        from repack_dfly2 import shard_axis
        if ".ffn.experts." in name:
            base, tail = name.split(".experts.")
            expert, proj, part = tail.split(".")
            down = proj == "w2"
            key = base + ".experts." + ("down." if down else "gate_up.") + part
            pieces = [rank[key][int(expert)] for rank in self.ranks]
            if not down:
                pieces = [x.unflatten(-1, (2, -1))[:, :, int(proj == "w3")].flatten(1) for x in pieces]
            full = torch.cat(pieces, dim=int(down))
            return full.view(torch.int8 if part == "weight" else torch.uint8)
        parts = [(r[name] if name in r.entries else torch.cat((r[name+".wh"], r[name+".we"]), 1))
                 for r in self.ranks]
        axis = shard_axis(name)
        if axis is None:
            if not torch.equal(*parts):
                raise ValueError(f"replicas differ: {name}")
            return parts[0]
        return torch.cat(parts, dim=axis)


class CheckpointReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os
        from pathlib import Path
        from dump_fixtures import SCRATCH
        cls.fixtures = Path(os.environ.get("DFLY2_FIXTURES", SCRATCH / "fixtures"))
        path = Path(os.environ.get("DFLY2_TP2", cls.fixtures / "tp2"))
        if not path.exists():
            raise unittest.SkipTest("generate the local TP2 pack first")
        torch.set_num_threads(6)
        cls.weights = JoinedWeights(path)

    def test_all_2392_tensors_reconstruct(self):
        source = Weights.draft(DEFAULT_MODEL)
        self.assertEqual(len(source.entries), 2392)
        for key in source.entries:
            actual, expected = self.weights[key], source[key]
            self.assertEqual(actual.dtype, expected.dtype, key)
            self.assertTrue(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), key)

    def test_all_rounds_reconstruct(self):
        from dfly2_ref import draft_round
        from dump_fixtures import E2E_CASES, TARGET, load_fixture, target_weights
        target = target_weights(TARGET)
        for batch, length in E2E_CASES:
            label = f"B{batch}_L{length}"
            with self.subTest(case=label):
                cell = load_fixture(self.fixtures / "dfly2_e2e_fixture" / label)
                probes = draft_round(self.weights, target, *(cell[k] for k in (
                    "anchor_ids", "anchor_pos", "prev_hidden", "rings", "plane", "indices")))
                for key, actual in probes.items():
                    self.assertTrue(torch.equal(actual.view(torch.uint8), cell[key].view(torch.uint8)),
                                    (label, key))
                print(f"TP2 {label} {len(probes)} probes bit-exact; max_abs=0 cosine=1 "
                      f"top1={probes['draft_tokens'].numel()}/{batch*5}")

    def test_padded_indices_fixture(self):
        from dump_fixtures import load_fixture
        cell = load_fixture(self.fixtures / "dfly2_e2e_fixture" / "B2_L300")
        ids = cell["indices"]
        self.assertEqual(tuple(ids.shape), (3, 2, 512))
        self.assertEqual(ids.dtype, torch.int64)
        self.assertEqual(cell["anchor_pos"].tolist(), [300, 299])
        for stream, count in enumerate((300, 299)):
            expected = torch.arange(count).expand(3, -1)
            self.assertTrue(torch.equal(ids[:, stream, :count].sort().values, expected))
            self.assertTrue((ids[:, stream, count:] == -1).all())

    def test_split_k_merge_fixture(self):
        from dump_fixtures import load_fixture
        f = load_fixture(self.fixtures / "dfly2_attn_fixture")
        m, l, o = (f[k].transpose(2, 3).flatten(1, 2) for k in ("pm", "pl", "po"))
        logits = (f["q"].float() @ f["kv_blk"][0].float().T) * 512**-.5
        sink = f["attn_sink"][None, :, None]
        mx = torch.maximum(torch.maximum(m.amax(-1, keepdim=True), logits.amax(-1, keepdim=True)), sink)
        alpha, beta = (m - mx).exp(), (logits - mx).exp()
        total = (alpha * l).sum(-1, keepdim=True) + beta.sum(-1, keepdim=True) + (sink-mx).exp()
        out = ((alpha[..., None] * o).sum(-2) + beta @ f["kv_blk"][0].float()) / total
        torch.testing.assert_close(out.to(BF), f["merged"], atol=2e-5, rtol=.008)


if __name__ == "__main__":
    unittest.main()
