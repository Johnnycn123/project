"""Checks for the pre-holdout supplement using only calibration records."""
import copy
import unittest

import study5_budget as b
from autonomy_lab import study5 as s5, study5_run as run


class BudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selects = run.load_selects()
        cls.balance = b.read_json(b.BALANCE)
        cls.frequency = b.read_json(s5.FREQUENCY_PATH)
        cls.pilot = b.lp.read_gz(run.PILOT_PATH)

    def test_truncation_precedes_ranking_and_preserves_shared_rules(self):
        for role, selection in self.selects.items():
            info = self.balance["roles"][role]
            rows = selection["cells"]["S"]["candidates"] + info["added"]
            self.assertEqual([c["index"] for c in rows], list(range(48)))
            self.assertEqual(info["silent48"], b.best(rows))
            for cell, pair in info["paired"].items():
                candidates = selection["cells"][cell]["candidates"]
                self.assertEqual(pair, b.matched(candidates))
                for side, indices in pair["indices"].items():
                    self.assertEqual(indices[:7], list(range(7)))
                    eligible = [i for i, c in enumerate(candidates) if i >= 7 and c["method_name"] == side]
                    self.assertEqual(indices[7:], eligible[:pair["per_side"]])
                    self.assertEqual(len(indices), 7 + pair["per_side"])
        self.assertEqual(self.balance["roles"]["x4"]["paired"]["N1/2"]["winners"]["new"], 9)

    def test_augment_preserves_all_original_arms(self):
        p = run.build_protocol(self.selects, self.frequency, self.pilot, commit="fixture")
        original = copy.deepcopy(p["arms"])
        b.augment(p, self.selects, copy.deepcopy(self.balance))
        self.assertEqual(set(p["arms"]) - set(original), {"x4/N1/2/matched-9"})
        self.assertEqual({k: p["arms"][k] for k in original}, original)
        for role, info in p["balance"].items():
            self.assertEqual(p["arms"][info["reference"]]["candidate"], info["silent48"])
            for cell, group in info["paired"].items():
                for side, name in group["arms"].items():
                    arm = p["arms"][name]
                    self.assertEqual((arm["role"], arm["cell"], arm["candidate"]),
                                     (role, cell, group["winners"][side]))

    def test_missing_controls_and_nonfinite_scores(self):
        with self.assertRaises(ValueError):
            b.matched(self.selects["x4"]["cells"]["Q1"]["candidates"][:7])
        for cost in (float("nan"), True, float("inf")):
            with self.assertRaises(ValueError):
                b.summarize(self.selects["x4"], [{"costs": [cost] * 60}])
