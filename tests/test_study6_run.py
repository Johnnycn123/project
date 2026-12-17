"""STUDY-006 held-out plan, sample size and analysis readings."""

from __future__ import annotations

import math
import unittest

from autonomy_lab import stats
from autonomy_lab import study6 as s6
from autonomy_lab import study6_analysis as a6
from autonomy_lab import study6_run as r6
from autonomy_lab.study import method_from_dict

THRESHOLDS = s6.condition("x32")["thresholds_us"]


def select_of(cells: dict) -> dict:
    """A minimal selection record: per cell, candidates given as policies, ranked in the listed order."""
    out = {"thresholds_us": THRESHOLDS, "cells": {}}
    for cell, policies in cells.items():
        candidates = [{"index": i, "method": s6.cell_method(cell, policy, THRESHOLDS)} for i, policy in
                      enumerate(policies)]
        out["cells"][cell] = {"candidates": candidates, "selected": 0, "ranked": list(range(len(candidates)))}
    return out


def chosen(cell: str, index: int, select: dict) -> dict:
    return {"cell": cell, "index": index, "name": select["cells"][cell]["candidates"][index]["method"]["name"]}


class PlanTests(unittest.TestCase):
    def setUp(self):
        fast, progressive = s6.anchor("fast"), s6.anchor("progressive")
        self.main = select_of({"S": [progressive, fast], **{f"Q{b}": [fast] for b in s6.BUDGETS}, "F": [fast]})
        self.null = select_of({"N1/4": [progressive]})
        self.finalists_main = {"p_dagger": "1/4", "chosen": {"S": chosen("S", 1, self.main),
                                                             "Q": chosen("Q1/4", 0, self.main),
                                                             "F": chosen("F", 0, self.main)}}
        self.finalists_null = {"chosen": {"N": chosen("N1/4", 0, self.null)}}

    def test_the_plan_holds_the_main_resource_descriptive_and_anchor_arms(self):
        arms = r6.arm_plan(self.main, self.null, self.finalists_main, self.finalists_null)
        self.assertEqual(sorted(arms), sorted(["S", "Q", "F", "N", "R", "Q1/8", "Q1/2", "Q1",
                                               "A/precise", "A/fast", "A/progressive"]))
        self.assertEqual(arms["S"]["candidate"], 1)                   # the finalist, not the selection winner
        self.assertEqual(arms["Q"]["method"]["calendar"], ["bernoulli", 0.25])
        self.assertEqual(arms["F"]["method"]["feedback"], "free")
        self.assertEqual(arms["N"]["method"]["feedback"], "uninformative")
        self.assertTrue(all(arms[a]["detailed"] for a in ("S", "Q", "F", "N", "R")))
        self.assertFalse(arms["Q1"]["detailed"])

    def test_the_resource_arm_runs_the_silent_rule_on_the_paid_calendar_with_deliveries_masked(self):
        arms = r6.arm_plan(self.main, self.null, self.finalists_main, self.finalists_null)
        r = arms["R"]["method"]
        self.assertEqual((r["feedback"], r["calendar"]), ("masked", ["bernoulli", 0.25]))
        self.assertEqual(method_from_dict(r).policy, method_from_dict(arms["S"]["method"]).policy)

    def test_a_finalist_that_does_not_match_its_selection_record_stops_the_plan(self):
        broken = {**self.finalists_main, "chosen": {**self.finalists_main["chosen"],
                                                    "S": {"cell": "S", "index": 1, "name": "another"}}}
        with self.assertRaises(ValueError):
            r6.arm_plan(self.main, self.null, broken, self.finalists_null)


class SampleSizeTests(unittest.TestCase):
    def test_the_rule_is_the_designs_formula_clipped_to_its_range(self):
        self.assertEqual(r6.sample_size(0.0), r6.SAMPLE_SIZE["min"])
        self.assertEqual(r6.sample_size(1.0), r6.SAMPLE_SIZE["max"])
        sd = 0.025
        t = stats.t_quantile(0.975, 39)
        expected = math.ceil((t * sd / 0.003) ** 2)
        self.assertTrue(r6.SAMPLE_SIZE["min"] < expected < r6.SAMPLE_SIZE["max"])
        self.assertEqual(r6.sample_size(sd), expected)


class ReadingTests(unittest.TestCase):
    def test_engineering_and_sign_readings(self):
        self.assertEqual(a6.engineering_reading(0.06, 0.08, 0.05), "above delta_J")
        self.assertEqual(a6.engineering_reading(-0.01, 0.049, 0.05), "below delta_J")
        self.assertEqual(a6.engineering_reading(0.04, 0.06, 0.05), "undecided")
        self.assertEqual(a6.sign_reading(0.001, 0.01), "strict improvement supported")
        self.assertEqual(a6.sign_reading(-0.01, 0.0), "strict improvement excluded")
        self.assertEqual(a6.sign_reading(-0.01, 0.01), "undecided")

    def test_the_episode_bootstrap_is_reproducible(self):
        values = [0.01 * ((i * 7) % 11 - 5) for i in range(50)]
        first = a6.bootstrap(values, 0.95, 123, 2000)
        self.assertEqual(first, a6.bootstrap(values, 0.95, 123, 2000))
        self.assertLess(first["low"], sum(values) / len(values))
        self.assertGreater(first["high"], sum(values) / len(values))

    def test_a_charged_free_symbol_is_refused(self):
        record = {"episode": 0, "ledger": {"feedback": 128}}
        plan = {"free": True}
        original = a6.a5.check_record
        a6.a5.check_record = lambda *args, **kwargs: None
        try:
            with self.assertRaises(a6.IntegrityError):
                a6.check_record(record, {}, plan, "F")
            a6.check_record({"episode": 0, "ledger": {"feedback": 0}}, {}, plan, "F")
        finally:
            a6.a5.check_record = original


if __name__ == "__main__":
    unittest.main()
