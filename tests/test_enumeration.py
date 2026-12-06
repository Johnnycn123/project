import random
import unittest
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from autonomy_lab.enumeration import (FREE_CURRENT_QUEUE, NO_ADVANCE_FEEDBACK, Action, QueueState, Result,
                                      TwoTickProblem, run, solve)
from autonomy_lab.experiment import load_case
from autonomy_lab.information import Inbox, Notice, NoticeKind
# The analytic solver is an oracle for ReferenceCrossCheckTests only; the enumerator never imports it.
from autonomy_lab.reference import TwoTickCase, two_tick_losses


ROOT = Path(__file__).resolve().parents[1]
# Read the benchmark through the reviewed loader, then pass only its parameter values on.
STANDARD = TwoTickProblem(**vars(load_case((ROOT / "examples" / "two_tick.json").read_bytes())))
E, B = QueueState.EARLY, QueueState.LATE
FAST, PRECISE, PROGRESSIVE = Action.FAST, Action.PRECISE, Action.PROGRESSIVE
# Hand-checkable nonstandard input: p = 1/3, prior 1, fast 1/2, precise 1/4, weights (2, 1),
# refinement costs 1/12 in E and 1/6 in B.
HAND_CASE = TwoTickProblem(F(1, 3), F(1), F(1, 2), F(1, 4), F(2), F(1), F(1, 12), F(1, 6))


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


def both_conditions(problem: TwoTickProblem, progressive: bool):
    return (solve(problem, NO_ADVANCE_FEEDBACK, progressive=progressive),
            solve(problem, FREE_CURRENT_QUEUE, progressive=progressive))


def tables(solution) -> list:
    """Decision tables of every optimal policy, in canonical order."""
    return [entry.policy.actions for entry in solution.optimal]


def cross_check_inputs() -> list:
    """Named inputs, a grid reaching d_E < 0, = 0, > 0 and d_B = 0, and a seeded rational sample.

    The sample uses only ``random.Random(20261206).random()``, whose sequence Python keeps fixed
    across versions for an integer seed, so every interpreter checks the same 300 inputs.
    """
    named = [STANDARD, HAND_CASE, replace(STANDARD, early_refinement_cost=F(1, 4)),
             replace(STANDARD, early_probability=F(1, 4), early_refinement_cost=F(1, 5)),
             replace(STANDARD, early_probability=F(1, 4), late_refinement_cost=F(1, 5))]
    grid = [TwoTickProblem(p, prior, fast, precise, w1, w2, k_early, k_late)
            for p, (prior, fast, precise), (w1, w2), k_early, k_late in product(
                (F(0), F(1, 3), F(1, 2), F(1)),
                ((F(1), F(1), F(1)), (F(1), F(1), F(0)), (F(1), F(1, 2), F(1, 2)), (F(1), F(1, 2), F(1, 4)),
                 (F(2), F(1, 2), F(0)), (F(1), F(0), F(0))),
                ((F(1), F(1)), (F(1, 8), F(1)), (F(2), F(1)), (F(1), F(3))),
                (F(0), F(1, 10), F(1)), (F(0), F(1, 10), F(1)))]
    rng = random.Random(20261206)

    def draw(low: int, high: int) -> int:
        return low + int(rng.random() * (high - low + 1))

    sample = []
    for _ in range(300):
        prior = F(draw(0, 20), draw(1, 6))
        fast = prior * F(draw(0, 10), 10)
        sample.append(TwoTickProblem(
            F(draw(0, 12), 12), prior, fast, fast * F(draw(0, 10), 10),
            F(draw(1, 30), draw(1, 10)), F(draw(1, 30), draw(1, 10)),
            F(draw(0, 20), draw(1, 20)), F(draw(0, 20), draw(1, 20))))
    return named + grid + sample


def described(problem: TwoTickProblem) -> dict:
    return {name: str(value) for name, value in vars(problem).items()}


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
                        maps = [entry.policy.actions for entry in solution.policies]
                        self.assertEqual(len(set(maps)), len(maps))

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


class BoundaryTests(unittest.TestCase):
    def test_zero_probability_state_is_still_priced_but_carries_no_weight(self):
        late_only = replace(STANDARD, early_probability=F(0))
        early_only = replace(STANDARD, early_probability=F(1))
        expected = (
            (late_only, False, F(5, 4), [(PRECISE,)], [(a, PRECISE) for a in (FAST, PRECISE)]),
            (late_only, True, F(5, 4), [(PRECISE,), (PROGRESSIVE,)],
             [(a, b) for a in Action for b in (PRECISE, PROGRESSIVE)]),
            (early_only, False, F(1), [(FAST,)], [(FAST, b) for b in (FAST, PRECISE)]),
            (early_only, True, F(1), [(FAST,), (PROGRESSIVE,)], [(a, b) for a in (FAST, PROGRESSIVE) for b in Action]),
        )
        for problem, progressive, value, blind_best, full_best in expected:
            blind, full = both_conditions(problem, progressive)
            with self.subTest(p=problem.early_probability, progressive=progressive):
                self.assertEqual((blind.optimal_loss, full.optimal_loss), (value, value))
                self.assertEqual((tables(blind), tables(full)), (blind_best, full_best))
                # Optimal maps price the impossible branch differently; it carries zero weight.
                impossible = 0 if problem.early_probability == 0 else 1
                self.assertGreater(len({entry.outcomes[impossible].loss for entry in full.optimal}), 1)

    def test_homogeneous_results_remove_the_flip(self):
        same = replace(STANDARD, precise_variance=STANDARD.fast_variance)
        late = {action: run(same, B, action) for action in Action}
        self.assertEqual({outcome.loss for outcome in late.values()}, {F(3, 2)})
        # Equal variances: either result gives the same loss; the later stage is reported.
        self.assertEqual(late[PROGRESSIVE].delivered, Result.PRECISE)
        expected = ((False, [(FAST,)], [(FAST, FAST), (FAST, PRECISE)]),
                    (True, [(FAST,), (PROGRESSIVE,)], [(a, b) for a in (FAST, PROGRESSIVE) for b in Action]))
        for progressive, blind_best, full_best in expected:
            blind, full = both_conditions(same, progressive)
            with self.subTest(progressive=progressive):
                self.assertEqual((blind.optimal_loss, full.optimal_loss), (F(5, 4), F(5, 4)))
                self.assertEqual((tables(blind), tables(full)), (blind_best, full_best))

    def test_optimal_action_that_does_not_flip(self):
        steady = replace(STANDARD, first_weight=F(1, 8))  # d_E = 1/16 - 1/4 < 0
        for progressive in (False, True):
            blind, full = both_conditions(steady, progressive)
            with self.subTest(progressive=progressive):
                self.assertEqual((blind.optimal_loss, full.optimal_loss), (F(3, 8), F(3, 8)))
                self.assertEqual((blind.witness.policy.actions, full.witness.policy.actions),
                                 ((PRECISE,), (PRECISE, PRECISE)))
        # The grant in E still comes before refinement ends, so the progressive action delivers
        # the fast result there: fast_E + k_E = 9/16, not precise_E + k_E = 3/8.
        self.assertEqual((run(steady, E, PROGRESSIVE).loss, run(steady, E, PRECISE).loss), (F(9, 16), F(3, 8)))
        self.assertEqual(tables(solve(steady, NO_ADVANCE_FEEDBACK, progressive=True)), [(PRECISE,)])

    def test_tied_optimum_across_every_blind_action(self):
        # k_E + k_B = 1/4 lifts the progressive row to the 5/4 shared by both exclusive rows.
        tie = replace(STANDARD, early_refinement_cost=F(1, 4))
        blind, full = both_conditions(tie, True)
        self.assertEqual([entry.expected_loss for entry in blind.policies], [F(5, 4)] * 3)
        self.assertEqual(tables(blind), [(FAST,), (PRECISE,), (PROGRESSIVE,)])
        self.assertEqual(blind.witness.policy.actions, (FAST,))
        self.assertEqual((full.optimal_loss, tables(full)), (F(9, 8), [(FAST, PRECISE), (FAST, PROGRESSIVE)]))

    def test_state_specific_refinement_costs_are_not_interchangeable(self):
        charged = replace(STANDARD, early_probability=F(1, 4), early_refinement_cost=F(1, 5))
        swapped = replace(charged, early_refinement_cost=F(0), late_refinement_cost=F(1, 5))
        found = []
        for problem in (charged, swapped):
            blind, full = both_conditions(problem, True)
            found.append((blind.optimal_loss, full.optimal_loss, blind.witness.policy.actions))
        self.assertEqual(found, [(F(99, 80), F(19, 16), (PROGRESSIVE,)), (F(5, 4), F(19, 16), (PRECISE,))])

    def test_hand_checked_nonstandard_case_tick_by_tick(self):
        per_tick = {  # (tick 1, tick 2, refinement cost)
            (E, FAST): (F(1), F(1, 2), F(0)), (E, PRECISE): (F(2), F(1, 4), F(0)),
            (E, PROGRESSIVE): (F(1), F(1, 2), F(1, 12)), (B, FAST): (F(2), F(1, 2), F(0)),
            (B, PRECISE): (F(2), F(1, 4), F(0)), (B, PROGRESSIVE): (F(2), F(1, 4), F(1, 6)),
        }
        for (state, action), parts in per_tick.items():
            outcome = run(HAND_CASE, state, action)
            with self.subTest(state=state.value, action=action.value):
                self.assertEqual((*outcome.tick_losses, outcome.refinement_cost), parts)
        found = {}
        for progressive in (False, True):
            blind, full = both_conditions(HAND_CASE, progressive)
            found[progressive] = (blind.optimal_loss, full.optimal_loss, tables(blind), tables(full))
        self.assertEqual(found, {False: (F(13, 6), F(2), [(FAST,)], [(FAST, PRECISE)]),
                                 True: (F(77, 36), F(2), [(PROGRESSIVE,)], [(FAST, PRECISE)])})


class ReferenceCrossCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enumerated = []
        for problem in cross_check_inputs():
            values = {}
            for progressive in (False, True):
                blind, full = both_conditions(problem, progressive)
                values[progressive] = (blind.optimal_loss, full.optimal_loss)
            cls.enumerated.append((problem, values))

    def test_every_input_matches_the_analytic_reference(self):
        self.assertEqual(len(self.enumerated), 5 + 864 + 300)
        for problem, values in self.enumerated:
            case = TwoTickCase(**vars(problem))
            for progressive, found in values.items():
                expected = two_tick_losses(case, progressive=progressive)
                with self.subTest(progressive=progressive, **described(problem)):
                    self.assertEqual(found, (expected.no_advance_feedback, expected.free_current_queue))

    def test_closed_form_holds_with_the_positive_part_of_d_E(self):
        # Plan section 3 gives G(h) for d_E > 0. On the whole domain, d_E enters as max(d_E, 0).
        regimes = set()
        for problem, values in self.enumerated:
            p, w1, w2 = problem.early_probability, problem.first_weight, problem.second_weight
            gain = problem.fast_variance - problem.precise_variance
            d_early = w1 * (problem.prior_variance - problem.fast_variance) - w2 * gain
            regimes.add((d_early > 0) - (d_early < 0))
            exclusive = min(p * max(d_early, 0), (1 - p) * w2 * gain)
            refine = p * problem.early_refinement_cost + (1 - p) * problem.late_refinement_cost
            with self.subTest(**described(problem)):
                self.assertEqual(values[False][0] - values[False][1], exclusive)
                self.assertEqual(values[True][0] - values[True][1], min(exclusive, refine))
        self.assertEqual(regimes, {-1, 0, 1})
