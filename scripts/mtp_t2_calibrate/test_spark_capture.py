import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
from safetensors import deserialize
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
import merge_spark_capture as cap


def digest(b):
    return hashlib.sha256(b).digest()


def raw(rank, *, base=True, prompts=(8, 9), valid=3, rows=5, golden=False, greedy=False):
    """Independent little-endian encoder. Build teacher rows for the *full* vocabulary."""
    v = 129280
    table = digest(bytes(v * 2))
    buf = bytearray(b"MTP2CAP1" + struct.pack("<QQIIfI", 0, 0, rank, int(base), 0, 0) + table * 2)
    oracle = []
    vocab = np.arange(v, dtype=np.int32)
    for i, prompt in enumerate(prompts):
        start = 2 + i * 3
        inputs = [10, 11, 12, 13, 14]
        ys = (np.arange(5)[:, None] + 2 + vocab // 64640).astype("<f4")
        if not golden:
            # Ties on both ranks, winners at different IDs for each position.
            ys = ((vocab[None, :] * 37 + 101 * np.arange(5)[:, None]) % 733).astype("<f4") / 33
        full_ids = np.stack([np.lexsort((vocab, -y))[:64] for y in ys])
        full_vals = np.take_along_axis(ys, full_ids, axis=1)
        full_lse = np.logaddexp.reduce(ys.astype("d"), axis=1)
        picks = (inputs[1:valid] + [99] + [-1] * (5 - valid))
        if greedy:
            picks = [int(x) for x in full_ids[:valid, 0]] + [-1] * (5 - valid)
            inputs[1:valid] = picks[:valid - 1]
        buf.extend(struct.pack("<5Q", i, start, start + 1, start + 2, 8))
        buf.extend(digest(struct.pack("<i", prompt)))
        buf.extend(struct.pack("<5i", *inputs))
        cut = golden and i == 1 and rank == 0
        if cut:
            picks[2:] = [-1] * 3
        buf.extend(struct.pack("<5i", *(picks if rank == 0 else [-1] * 5)))
        buf.extend(struct.pack("<IIff4BI", rows, (2 if cut else valid) if rank == 0 else 0, 0, 0, 2, 0, 0, int(cut),
                               int(rank == 0 and greedy)))
        lo = 64640 * rank
        for y in ys[:rows, lo:lo + 64640]:
            ids = np.argsort(-y, kind="stable")[:64]
            buf.extend((lo + ids).astype("<i4").tobytes())
            buf.extend(y[ids].tobytes())
            buf.extend(struct.pack("<f", np.logaddexp.reduce(y.astype("d"))))
        h = np.broadcast_to(np.arange(0x3f85, 0x3f8a, dtype="<u2")[:, None], (5, 5120))
        b = np.broadcast_to((np.arange(5, 10, dtype="<f4") + 10 * rank)[:, None], (5, 64640))
        if rank == 0:
            buf.extend(h.tobytes())
        if base:
            buf.extend(b.tobytes())
        oracle.append((full_ids, full_vals, full_lse, h, b, inputs, picks))
    return buf, oracle


class SparkCapture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = [self.root / f"rank{i}.bin" for i in range(2)]
        self.out = self.root / "replay"

    def files(self, **kw):
        joint = []
        for rank, path in enumerate(self.paths):
            blob, oracle = raw(rank, **kw)
            path.write_bytes(blob)
            joint.append(oracle)
        return joint

    def test_native_wire_golden(self):
        # Also produced through the Zig fake CUDA driver and actual rank writer.
        self.files(golden=True)
        for path, want in zip(self.paths, ("e8f730cad5a7e9c9c62b0ab100c3a9758993a3da0ba1616496d1edaa203c5296", "0d80633be3413ad053fa98435f5662f4dd1668a9b3ebe325c523f1c0c963c193")):
            self.assertEqual(digest(path.read_bytes()).hex(), want)
        cap.merge(*self.paths, self.out)

    def test_full_vocab_oracle_and_prompt_split(self):
        oracle = self.files(prompts=(42, 17, 42), valid=3)
        counts = cap.merge(*self.paths, self.out, 0.5)
        self.assertEqual(sum(r["valid_slots"] for r in counts.values()), 9)
        groups = {}
        for split in counts:
            folder = self.out / split
            m = json.loads((folder / "manifest.json").read_text())
            self.assertEqual(m["schema"], "dspark-t2-replay-v2")
            self.assertEqual(m["head_sha256"], digest(bytes(129280 * 2)).hex())
            for row in m["frames"]:
                self.assertEqual(groups.setdefault(row["group"], split), split)
                i = (row["pass_step"] - 3) // 3
                ids, values, lse, h, b0, ins, picks = oracle[0][i]
                path = folder / row["file"]
                with safe_open(path, framework="numpy") as f:
                    self.assertEqual(f.get_slice("h_draft_final").get_dtype(), "BF16")
                    self.assertEqual(f.get_tensor("base").shape, (5, 129280))
                    np.testing.assert_array_equal(f.get_tensor("base"), np.hstack((b0, oracle[1][i][4])))
                    np.testing.assert_array_equal(f.get_tensor("draft_input_tokens"), ins)
                    np.testing.assert_array_equal(f.get_tensor("target_tokens"), picks)
                    np.testing.assert_array_equal(f.get_tensor("tokens"), [ins[0], *picks])
                    self.assertEqual(f.get_tensor("valid_slots").item(), 3)
                    for key, expected in (("top_ids", ids), ("top_logits", values), ("teacher_argmax", ids[:, 0])):
                        t = f.get_tensor(key)
                        np.testing.assert_array_equal(t[:3], expected[:3])
                        np.testing.assert_array_equal(t[3:], 0 if key == "top_logits" else -1)
                    np.testing.assert_allclose(f.get_tensor("logsumexp")[:3], lse[:3], rtol=0, atol=3e-6)
                    self.assertNotEqual(picks[2], f.get_tensor("teacher_argmax")[2])
                bits = dict(deserialize(path.read_bytes()))["h_draft_final"]
                self.assertEqual(bits["shape"], [5, 5120])
                self.assertEqual(bits["data"], h.tobytes())
        self.assertEqual(len(set(groups.values())), 2)
        with self.assertRaises(FileExistsError):
            cap.merge(*self.paths, self.out)

    def test_every_prefix_and_feature_only(self):
        for valid in range(1, 6):
            with self.subTest(valid=valid):
                self.files(valid=valid, base=False, greedy=True)
                dest = self.root / str(valid)
                cap.merge(*self.paths, dest)
                with safe_open(next((dest / "train").glob("*.safetensors")), framework="numpy") as f:
                    self.assertNotIn("base", f.keys())
                    self.assertEqual(f.get_tensor("valid_slots").item(), valid)
                    np.testing.assert_array_equal(f.get_tensor("target_tokens"), f.get_tensor("teacher_argmax"))
        self.files(valid=2, rows=2, base=False)
        cap.merge(*self.paths, self.root / "short")

    def test_valid_prefix_runs_through_existing_markov_loss(self):
        import torch
        from markov import Correction, math_setup
        from safetensors.torch import load_file
        from train_mtp_t2 import loss

        torch.set_num_threads(2)
        math_setup()
        self.files(valid=2)
        cap.merge(*self.paths, self.out)
        frame = load_file(next((self.out / "train").glob("*.safetensors")))
        n = frame["valid_slots"].item()
        tokens = frame["tokens"][:n + 1].long().unsqueeze(0)
        base = frame["base"][None, :n]
        width = 4
        torch.manual_seed(19)
        correction = Correction(torch.randn(129280, width).half(), 2)
        logits = correction(base, tokens, torch.randn(129280, width).bfloat16())
        objective = loss(logits, tokens[:, 1:], frame["top_ids"][None, :n].long(),
                         frame["top_logits"][None, :n], frame["logsumexp"][None, :n], 0.5)
        objective.backward()
        self.assertTrue(objective.isfinite())
        self.assertTrue(correction.right.grad.isfinite().all() and correction.right.grad.abs().max() > 0)

    def test_suppressed_draw_is_discarded_in_lockstep(self):
        self.files(base=False, prompts=(8, 9, 10))
        leader = bytearray(self.paths[0].read_bytes())
        at = 104
        struct.pack_into("<5i", leader, at + 92, *([-1] * 5))
        struct.pack_into("<I", leader, at + 116, 0)
        leader[at + 131] = 1  # serving policy replaced the first sampled token
        self.paths[0].write_bytes(leader)
        cap.merge(*self.paths, self.out)
        m = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(m["discarded_uncommitted"], 1)
        self.assertEqual(sum(r["frames"] for r in m["splits"].values()), 2)

    def test_invalid_or_unpaired_capture_is_never_published(self):
        self.files(base=False)
        good = [p.read_bytes() for p in self.paths]
        header = 104
        cases = [
            (1, 0, b"wrong", "header"),
            (1, 40, b"bad", "headers disagree"),
            (1, header, struct.pack("<Q", 1), "identity"),
            (1, header + 16, struct.pack("<Q", 2), "metadata"),
            (1, header + 40, b"wrong prompt", "identity"),
            (0, header + 92, struct.pack("<i", 99), "accepted prefix"),
            (0, header + 116, struct.pack("<I", 5), "accepted prefix"),
            (0, header + 136, struct.pack("<i", 100000), "teacher statistics"),
            (1, len(good[1]) - 1, None, "truncated"),
            (1, header, None, "different frame counts"),
        ]
        for rank, off, patch, message in cases:
            with self.subTest(message=message):
                p = self.paths[rank]
                data = good[rank]
                p.write_bytes(data[:off] if patch is None else data[:off] + patch + data[off + len(patch):])
                with self.assertRaisesRegex(ValueError, message):
                    cap.merge(*self.paths, self.out)
                self.assertFalse(self.out.exists())
                p.write_bytes(data)
        self.files(base=False, prompts=(42, 42))
        with self.assertRaisesRegex(ValueError, "distinct prompts"):
            cap.merge(*self.paths, self.out)


if __name__ == "__main__":
    unittest.main()
