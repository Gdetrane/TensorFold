"""Test reached-step labels, paired tau and held-out Platt calibration."""
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from calibrate_conf import decisions, fit, fit_report, logit
from dfly2_ref import metrics, summarize


class CalibrationTests(unittest.TestCase):
    def test_decisions_stop_after_first_rejection(self):
        ids = torch.tensor([[1, 0, 1, 0, 1], [1, 1, 1, 1, 1]])
        target = torch.tensor([[1, 1, 1, 0, 1], [1, 1, 1, 1, 1]])
        scores = torch.nn.functional.one_hot(ids, 2).float() * math.log(3)
        probes = {"logits": scores, "draft_tokens": ids}
        rows = list(decisions(probes, target, ["a", "b"]))
        self.assertEqual([r["k"] for r in rows], [0, 1, 0, 1, 2, 3, 4])
        self.assertEqual([r["accepted"] for r in rows], [1, 0, 1, 1, 1, 1, 1])
        self.assertTrue(all(abs(r["p_1"] - .75) < 1e-6 for r in rows))
        changed = {"logits": scores, "draft_tokens": target}
        summary = summarize([metrics(probes, changed, target)])
        self.assertEqual((summary["tau_bf16"], summary["tau_candidate"]), (4., 6.))
        self.assertFalse(summary["eligible"])
        summary = summarize([metrics(probes, probes, None)])
        self.assertIsNone(summary["tau_candidate"])
        self.assertIsNone(summary["eligible"])

    def test_held_out_reliability_and_prompt_isolation(self):
        with TemporaryDirectory() as tmp:
            train, test = (Path(tmp) / name for name in ("train", "test"))
            for path in (train, test):
                rows = [{"prompt_id": path.name, "k": k, "accepted": int(k < count), "p_1": p}
                        for p, count in ((.25, 2), (.75, 4)) for k in range(5)]
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            report = fit_report(train, test)
            self.assertAlmostEqual(report["TF_DS_DFLY2_CONF_A"], math.log(6)/(2*math.log(3)))
            self.assertAlmostEqual(report["TF_DS_DFLY2_CONF_B"], .5*math.log(8/3))
            self.assertAlmostEqual(report["before"]["ece"], .10)
            self.assertAlmostEqual(report["after"]["ece"], 0.)
            self.assertLess(report["after"]["nll"], report["before"]["nll"])
            with self.assertRaisesRegex(ValueError, "disjoint"):
                fit_report(train, train)

    def test_no_fit_for_unidentified_calibration(self):
        for pairs in ([], [(1., 0)], [(1., 0), (1., 1)], [(0., 0), (1., 1)]):
            with self.assertRaises(ValueError):
                fit(pairs)
        for p in (math.nan, math.inf, -1, 1.1):
            with self.assertRaises(ValueError):
                logit(p)
