import unittest
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

from autonomy_lab.enumeration import (FREE_CURRENT_QUEUE, NO_ADVANCE_FEEDBACK, Action, QueueState, Result,
                                      TwoTickProblem, run, solve)
from autonomy_lab.experiment import load_case
from autonomy_lab.information import Inbox, Notice, NoticeKind


ROOT = Path(__file__).resolve().parents[1]
# Read the benchmark through the reviewed loader, then pass only its parameter values on.
STANDARD = TwoTickProblem(**vars(load_case((ROOT / "examples" / "two_tick.json").read_bytes())))
E, B = QueueState.EARLY, QueueState.LATE
FAST, PRECISE, PROGRESSIVE = Action.FAST, Action.PRECISE, Action.PROGRESSIVE


def dispatch_views(feedback: bool) -> dict:
    """Protocol views at the dispatch decision, time 0, in each hidden queue state.

    Both trajectories receive their grant later and at different times. Free queue feedback, when
    present, is delivered at time 0, so it precedes the decision within that microsecond.
    """
    views = {}
    for symbol, (state, grant_us) in enumerate(((E, 10), (B, 30))):
        inbox = Inbox("leader")
        if feedback:
            inbox.deliver(Notice(NoticeKind.QUEUE_FEEDBACK, 0, symbol), 0)
        inbox.deliver(Notice(NoticeKind.GRANT, grant_us, 0), grant_us)
        views[state] = inbox.snapshot(0)
    return views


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


class PolicyEnumerationTests(unittest.TestCase):
    def test_counts_cover_every_map_including_zero_probability_branches(self):
        for p in (F(0), F(1, 2), F(1)):
            problem = replace(STANDARD, early_probability=p)
            for progressive, counts in ((False, (2, 4)), (True, (3, 9))):
                with self.subTest(p=p, progressive=progressive):
                    solutions = [solve(problem, views, progressive=progressive)
                                 for views in (NO_ADVANCE_FEEDBACK, FREE_CURRENT_QUEUE)]
                    self.assertEqual(tuple(len(solution.policies) for solution in solutions), counts)
                    for solution in solutions:
                        tables = [entry.policy.actions for entry in solution.policies]
                        self.assertEqual(len(set(tables)), len(tables))

    def test_standard_input_reproduces_the_hand_values(self):
        found = {}
        for progressive in (False, True):
            blind = solve(STANDARD, NO_ADVANCE_FEEDBACK, progressive=progressive).optimal_loss
            full = solve(STANDARD, FREE_CURRENT_QUEUE, progressive=progressive).optimal_loss
            found[progressive] = (blind, full, blind - full)
        self.assertEqual(found, {False: (F(5, 4), F(9, 8), F(1, 8)), True: (F(9, 8), F(9, 8), F(0))})

    def test_standard_enumeration_trace_in_canonical_order(self):
        # Full-information tables read (action in E, action in B).
        expected = (
            (False, NO_ADVANCE_FEEDBACK, {(FAST,): F(5, 4), (PRECISE,): F(5, 4)}),
            (False, FREE_CURRENT_QUEUE, {(FAST, FAST): F(5, 4), (FAST, PRECISE): F(9, 8),
                                         (PRECISE, FAST): F(11, 8), (PRECISE, PRECISE): F(5, 4)}),
            (True, NO_ADVANCE_FEEDBACK, {(FAST,): F(5, 4), (PRECISE,): F(5, 4), (PROGRESSIVE,): F(9, 8)}),
            (True, FREE_CURRENT_QUEUE, {
                (FAST, FAST): F(5, 4), (FAST, PRECISE): F(9, 8), (FAST, PROGRESSIVE): F(9, 8),
                (PRECISE, FAST): F(11, 8), (PRECISE, PRECISE): F(5, 4), (PRECISE, PROGRESSIVE): F(5, 4),
                (PROGRESSIVE, FAST): F(5, 4), (PROGRESSIVE, PRECISE): F(9, 8), (PROGRESSIVE, PROGRESSIVE): F(9, 8)}),
        )
        for progressive, views, table in expected:
            solution = solve(STANDARD, views, progressive=progressive)
            with self.subTest(progressive=progressive, sets=solution.information_sets):
                self.assertEqual([(entry.policy.actions, entry.expected_loss) for entry in solution.policies],
                                 list(table.items()))

    def test_witnesses_obey_the_dispatch_time_information(self):
        for feedback, cells in ((False, ((E, B),)), (True, ((E,), (B,)))):
            views = dispatch_views(feedback)
            for progressive in (False, True):
                solution = solve(STANDARD, views, progressive=progressive)
                with self.subTest(feedback=feedback, progressive=progressive):
                    self.assertEqual(solution.information_sets, cells)
                    for entry in solution.policies:
                        self.assertEqual(len(entry.policy.rules), len(cells))
                        executed = {outcome.state: outcome.action for outcome in entry.outcomes}
                        self.assertEqual(executed, {state: entry.policy.act(views[state]) for state in QueueState})
                        if not feedback:
                            self.assertEqual(executed[E], executed[B])
        blind, informed = dispatch_views(False), dispatch_views(True)
        # The grants differ after the decision, yet the decision views coincide without feedback.
        self.assertEqual(blind[E], blind[B])
        witness = solve(STANDARD, informed, progressive=False).witness
        self.assertEqual([outcome.action for outcome in witness.outcomes], [FAST, PRECISE])
        with self.assertRaises(ValueError):
            witness.policy.act(blind[E])
        # One blind progressive decision still delivers differently once each grant arrives.
        adaptive = solve(STANDARD, blind, progressive=True).witness
        self.assertEqual([(o.action, o.delivered, o.delivery_tick) for o in adaptive.outcomes],
                         [(PROGRESSIVE, Result.FAST, 1), (PROGRESSIVE, Result.PRECISE, 2)])

    def test_ties_are_all_kept_and_the_witness_comes_first(self):
        blind = solve(STANDARD, NO_ADVANCE_FEEDBACK, progressive=False)
        self.assertEqual([entry.policy.actions for entry in blind.optimal], [(FAST,), (PRECISE,)])
        self.assertEqual(blind.witness.policy.actions, (FAST,))
        full = solve(STANDARD, FREE_CURRENT_QUEUE, progressive=True)
        self.assertEqual([entry.policy.actions for entry in full.optimal],
                         [(FAST, PRECISE), (FAST, PROGRESSIVE), (PROGRESSIVE, PRECISE), (PROGRESSIVE, PROGRESSIVE)])
        self.assertIs(full.witness, full.optimal[0])

    def test_rejects_incomplete_views_and_an_ambiguous_mode(self):
        for views in ({E: ()}, {E: (), B: (), "C": ()}):
            with self.subTest(views=views), self.assertRaises(ValueError):
                solve(STANDARD, views, progressive=False)
        with self.assertRaises(TypeError):
            solve(STANDARD, NO_ADVANCE_FEEDBACK, progressive=1)
