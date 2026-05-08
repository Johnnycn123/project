import unittest
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

from autonomy_lab.enumeration import Action, QueueState, Result, TwoTickProblem, run
from autonomy_lab.experiment import load_case


ROOT = Path(__file__).resolve().parents[1]
# Read the benchmark through the reviewed loader, then pass only its parameter values on.
STANDARD = TwoTickProblem(**vars(load_case((ROOT / "examples" / "two_tick.json").read_bytes())))
E, B = QueueState.EARLY, QueueState.LATE
FAST, PRECISE, PROGRESSIVE = Action.FAST, Action.PRECISE, Action.PROGRESSIVE


class ConditionalLossTests(unittest.TestCase):
    def test_grant_and_readiness_fix_what_arrives_when(self):
        expected = {
            (E, FAST): (Result.FAST, 1), (E, PRECISE): (Result.PRECISE, 2), (E, PROGRESSIVE): (Result.FAST, 1),
            (B, FAST): (Result.FAST, 2), (B, PRECISE): (Result.PRECISE, 2), (B, PROGRESSIVE): (Result.PRECISE, 2),
        }
        for (state, action), arrival in expected.items():
            with self.subTest(state=state.value, action=action.value):
                outcome = run(STANDARD, state, action)
                self.assertEqual((outcome.delivered, outcome.delivery_tick), arrival)

    def test_each_tick_holds_the_prior_until_delivery(self):
        # Standard input: prior 1, fast 1/2, precise 1/4, unit weights, no refinement cost.
        expected = {
            (E, FAST): (F(1, 2), F(1, 2)), (E, PRECISE): (F(1), F(1, 4)), (E, PROGRESSIVE): (F(1, 2), F(1, 2)),
            (B, FAST): (F(1), F(1, 2)), (B, PRECISE): (F(1), F(1, 4)), (B, PROGRESSIVE): (F(1), F(1, 4)),
        }
        for (state, action), ticks in expected.items():
            with self.subTest(state=state.value, action=action.value):
                outcome = run(STANDARD, state, action)
                self.assertEqual(outcome.tick_losses, ticks)
                self.assertEqual(outcome.loss, sum(ticks))

    def test_tick_weights_scale_only_their_own_tick(self):
        problem = replace(STANDARD, first_weight=F(2), second_weight=F(3))
        self.assertEqual(run(problem, E, PRECISE).tick_losses, (F(2), F(3, 4)))
        self.assertEqual(run(problem, E, FAST).tick_losses, (F(1), F(3, 2)))

    def test_refinement_cost_follows_the_realised_queue_state(self):
        problem = replace(STANDARD, early_refinement_cost=F(1, 10), late_refinement_cost=F(1, 3))
        self.assertEqual(run(problem, E, PROGRESSIVE).loss, F(1) + F(1, 10))
        self.assertEqual(run(problem, B, PROGRESSIVE).loss, F(5, 4) + F(1, 3))
        for state in QueueState:
            for action in (FAST, PRECISE):
                with self.subTest(state=state.value, action=action.value):
                    self.assertEqual(run(problem, state, action).refinement_cost, 0)

    def test_rejects_inexact_or_inconsistent_inputs(self):
        for key, value in (("early_probability", F(-1, 2)), ("early_probability", F(3, 2)),
                           ("fast_variance", F(2)), ("precise_variance", F(3, 4)), ("precise_variance", F(-1)),
                           ("second_weight", F(0)), ("late_refinement_cost", F(-1)), ("first_weight", 1),
                           ("prior_variance", 1.0), ("early_refinement_cost", False)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                replace(STANDARD, **{key: value})
        for state, action in (("X", FAST), (E, "slow")):
            with self.subTest(state=state, action=action), self.assertRaises(ValueError):
                run(STANDARD, state, action)
