"""The contrast regression that generates STUDY-004's new candidates."""

from __future__ import annotations

import random
import unittest

from autonomy_lab import contrast_model as cm
from autonomy_lab.enumeration import Action
from autonomy_lab.fleet import LocalView


def view(group=0, delay=300, backlog=0, symbol=None, age=900):
    feedback = None if symbol is None else (symbol, 100_000 - age - 100, 100_000 - age)
    return LocalView(100_000, False, (delay,) * 8, feedback, backlog, None, group, "", 98_000, 97_000, False, False,
                     False)


class RidgeTests(unittest.TestCase):
    def test_the_fit_solves_the_normal_equations_and_shrinks_with_the_penalty(self):
        draw = random.Random(4)
        samples = [((), draw.gauss(1.0, 0.5)) for _ in range(80)] + [(("t",), draw.gauss(-1.0, 0.5)) for _ in range(5)]
        n0, n1 = 80, 5
        m0 = sum(v for k, v in samples if not k) / n0
        m1 = sum(v for k, v in samples if k) / n1
        previous = None
        for penalty in (0.1, 3.0, 30.0, 300.0):
            fit = cm.ridge(samples, penalty)
            mu, beta = fit["intercept"], fit["weights"]["t"]
            self.assertAlmostEqual(n0 * (m0 - mu) + n1 * (m1 - mu - beta), 0.0, places=9)
            self.assertAlmostEqual(n1 * (m1 - mu - beta) - penalty * beta, 0.0, places=9)
            if previous is not None:
                self.assertLess(abs(beta), abs(previous))      # a rare token is pulled towards the baseline
            previous = beta
        pooled = (n0 * m0 + n1 * m1) / (n0 + n1)
        self.assertAlmostEqual(cm.ridge(samples, 1e9)["intercept"], pooled, places=4)

    def test_the_fit_does_not_depend_on_the_order_of_the_records(self):
        draw = random.Random(9)
        samples = [((f"g{draw.randrange(3)}", f"d:{draw.randrange(2)}"), draw.gauss(0, 1)) for _ in range(200)]
        shuffled = list(samples)
        random.Random(1).shuffle(shuffled)
        self.assertEqual(cm.ridge(samples, 30.0), cm.ridge(shuffled, 30.0))


class RuleTests(unittest.TestCase):
    def setUp(self):
        values = {"smoothed_delay_us": [100, 300, 700, 1500, 3000], "last_delay_us": [100, 300, 700, 1500],
                  "cpu_backlog_us": [0, 0, 100, 2000], "since_grant_us": [1000, 2000, 5000],
                  "since_ack_us": [1000, 3000, 8000], "feedback_age_us": [800, 900, 1500, None]}
        self.history = cm.feature_spec(values, timing=False, symbol=False)
        self.symbol = cm.feature_spec(values, timing=True, symbol=True)

    def test_feature_specs_read_quartiles_and_the_symbol(self):
        cuts = dict(self.history["history_cuts"])
        self.assertEqual(cuts["smoothed_delay_us"], (300.0, 700.0, 1500.0))
        self.assertNotIn("feedback_age_us", cuts)
        self.assertEqual(self.symbol["split"], "symbol")
        self.assertIn("feedback_age_us", self.symbol["interactions"])
        self.assertIn("symbol:2", cm.row_tokens(view(symbol=2), self.symbol))
        self.assertNotIn("symbol:2", " ".join(cm.row_tokens(view(symbol=2), self.history)))

    def test_the_deployed_rule_takes_the_lowest_estimate_below_the_margin(self):
        draw = random.Random(3)
        rows = []
        for _ in range(400):
            v = view(group=draw.randrange(3), delay=draw.choice([200, 1000, 4000]), symbol=draw.randrange(3))
            for alternative in ("fast", "progressive"):
                effect = (-0.6 if v.feedback[0] == 0 else 0.4) if alternative == "fast" else 0.1
                rows.append({"view": v, "alternative": alternative, "D": effect + draw.gauss(0, 0.2)})
        fits = cm.fit_contrasts(rows, self.symbol, ["fast", "progressive"], 3.0)
        policy = cm.rule("precise", fits, self.symbol, 0.0)
        for symbol in (0, 1, 2):
            v = view(group=1, delay=1000, symbol=symbol)
            scores = {a: cm.predict(fits[a], cm.row_tokens(v, self.symbol)) for a in ("fast", "progressive")}
            fleet_scores = {a.value: s for a, s in policy.linear_scores(v).items()}
            for a in scores:
                self.assertAlmostEqual(scores[a], fleet_scores[a], places=12)
            best = min(scores, key=scores.get)
            expected = Action(best) if scores[best] < 0 else Action.PRECISE
            self.assertIs(policy.decide(v, True), expected)
        self.assertIs(policy.decide(view(symbol=0), True), Action.FAST)
        self.assertIs(policy.decide(view(symbol=2), True), Action.PRECISE)
        cautious = cm.rule("precise", fits, self.symbol, 5.0)
        self.assertIs(cautious.decide(view(symbol=0), True), Action.PRECISE)

    def test_additivity_fails_under_congestion(self):
        example = cm.additivity_counterexample()
        self.assertEqual(example["additive_prediction"], -2)
        self.assertEqual(example["joint_change"], 1)


if __name__ == "__main__":
    unittest.main()
