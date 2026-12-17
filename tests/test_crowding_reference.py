"""Decision 0010's two-tick bound with processor crowding, by exhaustive enumeration in exact arithmetic."""

from __future__ import annotations

import random
import unittest
from fractions import Fraction

from autonomy_lab import crowding_reference as cr

HALF = Fraction(1, 2)


class WorkedCaseTests(unittest.TestCase):
    def test_a_non_cancellable_refinement_meets_the_bound_and_decision_0002s_identity(self):
        case = cr.example(*cr.CASES["non-cancellable"])
        self.assertTrue(case["state_independent"])
        self.assertEqual(case["crowding"][("E", "progressive")], Fraction(1, 20))
        self.assertEqual(case["value"], Fraction(1, 20))
        self.assertEqual(case["bound"], case["value"])
        self.assertEqual(case["identity"], case["value"])

    def test_a_cancellable_refinement_makes_the_extra_cost_depend_on_the_state(self):
        case = cr.example(*cr.CASES["cancellable"])
        self.assertFalse(case["state_independent"])
        self.assertEqual(case["k_by_state"], {"E": 0, "B": Fraction(1, 20)})
        self.assertEqual(case["value"], Fraction(1, 40))
        self.assertNotIn(case["value"], case["identity_with_each_state_k"].values())
        self.assertEqual(case["identity_0002"], case["value"])
        with self.assertRaises(ValueError):
            cr.bound(case["crowding"], HALF)

    def test_a_slow_precise_path_leaves_only_p_times_k(self):
        case = cr.example(*cr.CASES["slow precise"])
        self.assertTrue(case["state_independent"])
        self.assertEqual(case["crowding"][("E", "precise")], Fraction(1, 10))
        k = case["crowding"][("E", "progressive")] - case["crowding"][("E", "fast")]
        self.assertEqual(case["bound"], HALF * k)
        self.assertEqual(case["value"], case["bound"])
        self.assertNotIn("identity", case)

    def test_a_refinement_that_never_overruns_leaves_nothing_to_learn(self):
        schedule = {**cr.BASE_SCHEDULE, "refine": (2, 6)}
        case = cr.example(schedule, False)
        self.assertEqual(case["bound"], 0)
        self.assertEqual(case["value"], 0)

    def test_the_worked_examples_serialise(self):
        document = cr.worked_examples()
        self.assertEqual(set(document["cases"]), set(cr.CASES))
        self.assertEqual(document["cases"]["cancellable"]["value"], "1/40")


class RandomSearchTests(unittest.TestCase):
    def test_no_schedule_beats_the_bound(self):
        draw = random.Random(20261217)
        checked = tight = 0
        for _ in range(3000):
            coarse = draw.randint(1, 3)
            schedule = {"coarse": coarse, "precise": draw.randint(coarse, 20),
                        "refine": tuple(draw.randint(0, 12) for _ in range(draw.randint(1, 3))),
                        "early_grant": coarse, "next_sample": 10, "next_job": draw.randint(1, 3),
                        "next_deadline": draw.randint(10, 16), "late_loss": Fraction(draw.randint(0, 20), 40)}
            prior = Fraction(draw.randint(50, 200), 100)
            fast_var = prior * Fraction(draw.randint(10, 99), 100)
            fine_var = fast_var * Fraction(draw.randint(5, 99), 100)
            w1, w2 = Fraction(draw.randint(1, 20), 10), Fraction(draw.randint(1, 20), 10)
            if w1 * (prior - fast_var) < w2 * (fast_var - fine_var):
                continue                                   # E must favour the coarse path's delivery
            p = Fraction(draw.randint(1, 99), 100)
            case = cr.example(schedule, False, prior=prior, fast_var=fast_var, fine_var=fine_var, w1=w1, w2=w2, p=p)
            self.assertTrue(case["state_independent"])
            self.assertLessEqual(case["value"], case["bound"])
            k = case["crowding"][("E", "progressive")] - case["crowding"][("E", "fast")]
            self.assertLessEqual(case["bound"], k)
            if "identity" in case:
                self.assertEqual(case["value"], case["identity"])
            checked += 1
            tight += case["value"] == case["bound"]
        self.assertGreater(checked, 1000)
        self.assertGreater(tight, 0)


if __name__ == "__main__":
    unittest.main()
