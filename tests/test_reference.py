import unittest
from dataclasses import replace
from fractions import Fraction as F

from autonomy_lab.reference import TwoTickCase, two_tick_losses


CASE = TwoTickCase(F(1, 2), F(1), F(1, 2), F(1, 4), F(1), F(1), F(0), F(0))


class TwoTickOracleTests(unittest.TestCase):
    def test_hand_calculated_reference(self):
        exclusive = two_tick_losses(CASE, progressive=False)
        self.assertEqual(exclusive.no_advance_feedback, F(5, 4))
        self.assertEqual(exclusive.free_current_queue, F(9, 8))
        self.assertEqual(exclusive.feedback_value, F(1, 8))
        progressive = two_tick_losses(CASE, progressive=True)
        self.assertEqual(progressive.no_advance_feedback, F(9, 8))
        self.assertEqual(progressive.free_current_queue, F(9, 8))
        self.assertEqual(progressive.feedback_value, 0)

    def test_costly_refinement_obeys_closed_form_in_switching_regime(self):
        for p in (F(0), F(1, 5), F(1, 2), F(4, 5), F(1)):
            for early_cost in (F(0), F(1, 10), F(1)):
                for late_cost in (F(0), F(1, 10), F(1)):
                    with self.subTest(p=p, early_cost=early_cost, late_cost=late_cost):
                        case = replace(CASE, early_probability=p, early_refinement_cost=early_cost,
                                       late_refinement_cost=late_cost)
                        expected = min(p / 4, (1 - p) / 4, p * early_cost + (1 - p) * late_cost)
                        self.assertEqual(two_tick_losses(case, progressive=True).feedback_value, expected)

    def test_one_mode_dominates_when_early_tracking_has_little_weight(self):
        case = replace(CASE, first_weight=F(1, 8))
        for progressive in (False, True):
            self.assertEqual(two_tick_losses(case, progressive=progressive).feedback_value, 0)

    def test_no_information_gain_when_measurements_are_identical_to_prior(self):
        case = replace(CASE, fast_variance=F(1), precise_variance=F(1))
        self.assertEqual(two_tick_losses(case, progressive=False).feedback_value, 0)

    def test_rejects_inconsistent_domain(self):
        for key, value in (("early_probability", F(2)), ("first_weight", F(0)),
                           ("early_refinement_cost", F(-1)), ("fast_variance", F(2)),
                           ("precise_variance", F(-1)), ("late_refinement_cost", 0.5)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(CASE, **{key: value})
