"""STUDY-005's staleness-aware candidate generator."""

from __future__ import annotations

import random
import unittest

from autonomy_lab import contrast_model as cm
from autonomy_lab import staleness_model as sm
from autonomy_lab.enumeration import Action
from autonomy_lab.fleet import LocalView

NOW = 200_000


def view(symbol=None, age=900, outstanding=False, group=0, delay=400):
    feedback = None if symbol is None else (symbol, NOW - age - 100, NOW - age)
    return LocalView(NOW, False, (delay,) * 8, feedback, 0, None, group, "", NOW - 3000, NOW - 4000, outstanding,
                     False, False)


HISTORY = cm.feature_spec({"smoothed_delay_us": [200, 400, 900], "last_delay_us": [200, 400, 900],
                           "cpu_backlog_us": [0], "since_grant_us": [1000, 3000], "since_ack_us": [1000, 4000],
                           "feedback_age_us": []}, timing=False, symbol=False)


def rows_where(effect, count=600, seed=1):
    draw = random.Random(seed)
    out = []
    for _ in range(count):
        symbol = draw.choice([None, 0, 1, 2])
        age = draw.choice([500, 1500, 30_000])
        outstanding = draw.random() < 0.5
        v = view(symbol, age, outstanding, group=draw.randrange(3))
        out.append({"view": v, "alternative": "fast", "D": effect(symbol, age, outstanding) + draw.gauss(0, 0.2)})
    return out


class StalenessTests(unittest.TestCase):
    def test_message_cells_are_shrunk_residual_means_and_rare_cells_get_nothing(self):
        rows = rows_where(lambda s, a, o: -1.0 if (s == 0 and a < 1100) else 0.5)
        fits = sm.fit(rows, HISTORY, ["fast"], 30.0, 10.0, 25)
        base = fits["fast"]["history"]
        cells = {}
        for r in rows:
            residual = r["D"] - cm.predict(base, cm.row_tokens(r["view"], HISTORY))
            cells.setdefault(sm.message_token(r["view"]), []).append(residual)
        for token, values in cells.items():
            expected = sum(sorted(values)) / (len(values) + 10.0) if len(values) >= 25 else None
            if expected is None:
                self.assertNotIn(token, fits["fast"]["message"])
            else:
                self.assertAlmostEqual(fits["fast"]["message"][token], expected, places=12)
        ignored = sm.fit(rows, HISTORY, ["fast"], 30.0, None, 25)
        self.assertEqual(ignored["fast"]["message"], {})

    def test_a_fresh_symbol_drives_the_rule_and_a_stale_one_does_not(self):
        rows = rows_where(lambda s, a, o: -1.0 if (s == 0 and a < 1100) else 0.5)
        fits = sm.fit(rows, HISTORY, ["fast"], 30.0, 10.0, 25)
        policy = sm.rule("precise", fits, HISTORY, 0.0)
        self.assertIs(policy.decide(view(0, 500), False), Action.FAST)
        self.assertIs(policy.decide(view(2, 500), False), Action.PRECISE)
        self.assertIs(policy.decide(view(0, 30_000), False), Action.PRECISE)     # the same symbol, stale
        self.assertIs(policy.decide(view(None), False), Action.PRECISE)
        self.assertEqual(sm.message_token(view(0, 30_000)), "symbol:0&feedback_age_us:5")
        for v in (view(0, 500), view(1, 1500), view(None), view(2, 30_000, True)):
            fleet = policy.linear_scores(v)[Action.FAST]
            self.assertAlmostEqual(fleet, sm.predict(fits, "fast", v, HISTORY), places=12)

    def test_the_interaction_failure_example(self):
        """An exclusive-or of the fresh symbol-0 cell and the outstanding flag: the additive rule is wrong somewhere."""
        example = sm.interaction_failure()

        def effect(s, a, o):
            cell = s == 0 and a < 1100
            key = f"{'cell' if cell else 'elsewhere'}, {'outstanding' if o else 'not outstanding'}"
            return example[key]

        rows = rows_where(effect, count=4000, seed=4)
        fits = sm.fit(rows, HISTORY, ["fast"], 30.0, 10.0, 25)
        policy = sm.rule("precise", fits, HISTORY, 0.0)
        cases = {"cell": view(0, 500, False), "elsewhere": view(2, 500, False)}
        wrong = 0
        for where, base in cases.items():
            for outstanding in (True, False):
                v = view(base.feedback[0], 500, outstanding)
                key = f"{where}, {'outstanding' if outstanding else 'not outstanding'}"
                best = Action.FAST if example[key] < 0 else Action.PRECISE
                wrong += policy.decide(v, False) is not best
        self.assertGreaterEqual(wrong, 1)


if __name__ == "__main__":
    unittest.main()
