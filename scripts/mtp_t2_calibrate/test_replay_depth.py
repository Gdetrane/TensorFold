import unittest

from replay_depth import Frame, accepted, simulate, verify_ms


class DepthReplay(unittest.TestCase):
    def test_prefix_and_censoring(self):
        proposals = [1, 2, 3, 4, 5]
        for k in range(5):
            self.assertEqual(accepted(proposals, proposals[:k] + [10]), (k, k))
            self.assertEqual(accepted(proposals, proposals[:k]), (k, 5))
        self.assertEqual(accepted(proposals, proposals), (5, 5))

    def test_rows_and_shared_pass(self):
        # One fully known failure, one censored observation after its first hit.
        f = [Frame(1, 8, 0, 0, 1), Frame(2, 42, 1, 5, 1)]
        for copies in (1, 4):
            for k in range(1, 6):
                v = simulate(f, copies, k)
                self.assertEqual(v["accepted"], [1, k])
                self.assertEqual(v["wasted"], [k, 2*k-1])
                ms = 2 * (verify_ms(copies * (1+k)) + 5)
                self.assertEqual(v["tok_s"], [round(1000 * copies * n / ms, 4) for n in (3, 2+k)])

    def test_threshold_uses_only_previous_visible_prefix_per_session(self):
        # 0.75^2 qualifies at tau=.55. Session 1 rejects its first token. Its
        # next round gets one proposal, while a new session still gets two.
        f = [Frame(1, 8, 0, 0, 1), Frame(1, 9, 5, 5, 5), Frame(2, 9, 5, 5, 5)]
        v = simulate(f, 1, 5, .55)
        self.assertEqual(v["granted"], 5)
        self.assertEqual(v["accepted"], [3, 3])


if __name__ == "__main__":
    unittest.main()
