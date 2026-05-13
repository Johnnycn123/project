"""Reviewer cross-check of every reported policy, including suboptimal policies."""

import unittest
from fractions import Fraction as F
from itertools import product

from autonomy_lab.enumeration import Action, QueueState, TwoTickProblem, solve


class PolicyValueReviewTests(unittest.TestCase):
    def test_all_policy_values_and_ties_relative_to_always_precise(self):
        fast, precise, refine = Action.FAST, Action.PRECISE, Action.PROGRESSIVE
        probabilities = (F(0), F(1, 7), F(1, 2), F(5, 7), F(1))
        variances = ((F(2), F(1), F(0)), (F(1), F(1), F(0)),
                     (F(5, 4), F(1, 2), F(1, 2)), (F(0), F(0), F(0)))
        weights = ((F(1), F(1)), (F(1, 3), F(2)), (F(3), F(2)))
        penalties = ((F(0), F(0)), (F(2, 9), F(1, 7)), (F(1, 3), F(0)))
        for p, (prior, vf, vs), (w1, w2), (ke, kb) in product(probabilities, variances, weights, penalties):
            case = TwoTickProblem(p, prior, vf, vs, w1, w2, ke, kb)
            # Always choosing precise costs the same in both states. Relative to it,
            # fast gains one early tick in E and loses accuracy on the second in B.
            base = w1 * prior + w2 * vs
            late_gap = w2 * (vf - vs)
            early_gap = late_gap - w1 * (prior - vf)
            early = {fast: early_gap, precise: F(0), refine: early_gap + ke}
            late = {fast: late_gap, precise: F(0), refine: kb}
            for allow_refine, informed in product((False, True), repeat=2):
                actions = (fast, precise, refine) if allow_refine else (fast, precise)
                early_view = ("message", 9)
                late_view = ("message", 3) if informed else early_view
                views = {QueueState.LATE: late_view, QueueState.EARLY: early_view}
                expected = {
                    (a, b): base + p * early[a] + (1 - p) * late[b]
                    for a, b in product(actions, repeat=2) if informed or a == b
                }
                best = min(expected.values())
                winners = {key for key, value in expected.items() if value == best}
                result = solve(case, views, progressive=allow_refine)

                def decisions(entry):
                    return entry.policy.act(early_view), entry.policy.act(late_view)

                with self.subTest(case=case, progressive=allow_refine, informed=informed):
                    self.assertEqual(len(result.policies), len(expected))
                    self.assertEqual({decisions(e): e.expected_loss for e in result.policies}, expected)
                    self.assertEqual({decisions(e) for e in result.optimal}, winners)
                    self.assertIn(decisions(result.witness), winners)
