"""Byte-level TP2 repacker checks using small deterministic tensors."""
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from inspect_checkpoint import Entry
from repack_dfly2 import CORR, half_bytes, interleave, layout


class RepackRoundTrip(unittest.TestCase):
    def test_interleave_codes_and_scales(self):
        rng = Random(23)
        for stripe in (128, 8):
            with self.subTest(stripe=stripe):
                # Four rows with three K stripes each. Recover w1/w3 directly
                # from alternating stripes, then concatenate the ranks' rows.
                shape = (4, 3 * stripe)
                gate, up = (rng.randbytes(4 * 3 * stripe) for _ in range(2))
                recovered_gate, recovered_up = bytearray(), bytearray()
                for rank in (0, 1):
                    bank = interleave(half_bytes(gate, shape, 0, rank),
                                      half_bytes(up, shape, 0, rank), stripe)
                    self.assertEqual(len(bank), 2 * 2 * 3 * stripe)
                    for offset in range(0, len(bank), 2 * stripe):
                        recovered_gate.extend(bank[offset:offset + stripe])
                        recovered_up.extend(bank[offset + stripe:offset + 2 * stripe])
                self.assertEqual(recovered_gate, gate)
                self.assertEqual(recovered_up, up)

    def test_half_bytes_rows_columns_and_replicas(self):
        raw = Random(24).randbytes(48)
        shape = (4, 6)  # Two bytes per element.
        self.assertEqual(b"".join(half_bytes(raw, shape, 0, r) for r in (0, 1)), raw)
        left, right = (half_bytes(raw, shape, 1, r) for r in (0, 1))
        self.assertEqual((len(left), len(right)), (24, 24))
        rows = [left[i:i+6] + right[i:i+6] for i in range(0, 24, 6)]
        self.assertEqual(b"".join(rows), raw)
        for rank in (0, 1):
            self.assertEqual(half_bytes(raw, shape, None, rank), raw)

    def test_split_wh_we_reconstructs_correction_projections(self):
        row_sharded = ("gate_proj", "up_proj", "attention.block_gate")
        replicated = ("attention.q_in", "attention.kv_in")
        rng = Random(25)
        with TemporaryDirectory() as tmp:
            entries = {}
            for name in (*row_sharded, *replicated):
                path = Path(tmp) / name
                path.write_bytes(rng.randbytes(64))
                entries[CORR + name + ".weight"] = Entry(path, 0, 64, "BF16", (4, 8))
            ranks = [{key: (shape, b"".join(chunks))
                      for key, _, shape, chunks in layout(entries, rank, split_wh_we=True)
                      if key.startswith(CORR)} for rank in (0, 1)]
            expected_keys = {key + part for key in entries for part in (".wh", ".we")}
            for rank in ranks:
                self.assertEqual(set(rank), expected_keys)
            for name in (*row_sharded, *replicated):
                with self.subTest(name=name):
                    key = CORR + name + ".weight"
                    expected = entries[key].read()
                    halves = []
                    for rank in ranks:
                        hshape, wh = rank[key + ".wh"]
                        eshape, we = rank[key + ".we"]
                        rows = 2 if name in row_sharded else 4
                        self.assertEqual(hshape, (rows, 4))
                        self.assertEqual(eshape, (rows, 4))
                        halves.append(b"".join(wh[i:i+8] + we[i:i+8]
                                               for i in range(0, rows * 8, 8)))
                    if name in row_sharded:
                        self.assertEqual(b"".join(halves), expected)
                    else:
                        self.assertEqual(halves, [expected, expected])


if __name__ == "__main__":
    unittest.main()
