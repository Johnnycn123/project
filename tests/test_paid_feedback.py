import unittest
from fractions import Fraction as F
from itertools import product

from autonomy_lab.channel import Frame, FrameKind, Physical
from autonomy_lab.enumeration import (FREE_CURRENT_QUEUE, NO_ADVANCE_FEEDBACK, Action, Policy, QueueState,
                                      TwoTickProblem)
# The REF-001 enumerator is an independent oracle for the cross-check below; the experiment only
# shares its action names and policy tables, never its timing or losses.
from autonomy_lab.enumeration import run as two_tick_run
from autonomy_lab.enumeration import solve as two_tick_solve
from autonomy_lab.information import NoticeKind
from autonomy_lab.kernel import Phase
from autonomy_lab.paid_feedback import (Broadcast, Estimation, HiddenState, Protocol, Scenario, Sensor,
                                        decision_view, run_experiment, simulate, solve_cell)


FAST, PRECISE, REFINE = Action.FAST, Action.PRECISE, Action.PROGRESSIVE
SILENT, FILLER, QUEUE_BIT = Protocol.SILENT, Protocol.UNINFORMATIVE, Protocol.QUEUE_BIT


def scenario(p=F(1, 2), prior=F(1), fast=F(1, 2), precise=F(1, 4), weights=(F(1), F(1)), costs=(F(0), F(0)),
             calendars=((5, 8), (5, 10)), background_payload=5):
    """The NET-001 sensing example: R = 8 bit/us, g = 0, a six-microsecond background frame."""
    background = Frame("bg", FrameKind.DATA, "background", ("sink",), 0, 1, background_payload, "background")
    return Scenario(
        Physical(8, 0),
        (HiddenState("early", p, (), costs[0]), HiddenState("late", 1 - p, (background,), costs[1])),
        Broadcast("fb", "arbiter", ("sensor",), 0, 1, 1, 0),
        Sensor("sensor", "follower", "obs", 1, 1, 2, 3, 5),
        Estimation(prior, fast, precise, weights),
        calendars, 12)


STANDARD = scenario()

# Hand derivation. Early: nothing queued, so the fast result leaves at 3 and the precise one at 5.
# Late: the background frame holds the channel for [0, 6), or [2, 8) behind a 2 us broadcast, and the
# sensing frame follows it. A progressive frame still waiting at 5 carries the precise result.
HAND_DELIVERY = {
    ("early", False): {FAST: (5, "fast"), PRECISE: (7, "precise"), REFINE: (5, "fast")},
    ("early", True): {FAST: (5, "fast"), PRECISE: (7, "precise"), REFINE: (5, "fast")},
    ("late", False): {FAST: (8, "fast"), PRECISE: (8, "precise"), REFINE: (8, "precise")},
    ("late", True): {FAST: (10, "fast"), PRECISE: (10, "precise"), REFINE: (10, "precise")},
}
VARIANCE = {"fast": F(1, 2), "precise": F(1, 4)}

SIX_CELLS = {
    (5, 8): {(False, SILENT): F(5, 4), (False, FILLER): F(3, 2), (False, QUEUE_BIT): F(3, 2),
             (True, SILENT): F(9, 8), (True, FILLER): F(3, 2), (True, QUEUE_BIT): F(3, 2)},
    (5, 10): {(False, SILENT): F(5, 4), (False, FILLER): F(5, 4), (False, QUEUE_BIT): F(9, 8),
              (True, SILENT): F(9, 8), (True, FILLER): F(9, 8), (True, QUEUE_BIT): F(9, 8)},
}
OPTIMAL_MAPS = {
    (5, 8): {(False, SILENT): {(FAST,), (PRECISE,)}, (False, FILLER): {(FAST,)},
             (False, QUEUE_BIT): {(FAST, FAST), (FAST, PRECISE)},
             (True, SILENT): {(REFINE,)}, (True, FILLER): {(FAST,), (REFINE,)},
             (True, QUEUE_BIT): set(product((FAST, REFINE), (FAST, PRECISE, REFINE)))},
    (5, 10): {(False, SILENT): {(FAST,), (PRECISE,)}, (False, FILLER): {(FAST,), (PRECISE,)},
              (False, QUEUE_BIT): {(FAST, PRECISE)},
              (True, SILENT): {(REFINE,)}, (True, FILLER): {(REFINE,)},
              (True, QUEUE_BIT): set(product((FAST, REFINE), (PRECISE, REFINE)))},
}
# (broadcast cost, information gain, net gain, value of optional feedback) for exclusive, progressive.
COMPARISONS = {
    (5, 8): {False: (F(1, 4), F(0), F(-1, 4), F(0)), True: (F(3, 8), F(0), F(-3, 8), F(0))},
    (5, 10): {False: (F(0), F(1, 8), F(1, 8), F(1, 8)), True: (F(0), F(0), F(0), F(0))},
}


def sensing_frame(run):
    (record,) = [r for r in run.frames if r.frame.frame_id == "obs"]
    return record


def intervals(run):
    return {r.frame.frame_id: (r.start_us, r.end_us) for r in run.frames}


def accounts(ledger):
    return ledger.data_us, ledger.feedback_us, ledger.grant_us, ledger.ack_us, ledger.idle_us


class StandardExperiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = {result.calendar: result for result in run_experiment(STANDARD)}

    def cell(self, calendar, progressive, protocol):
        return self.results[calendar].cell(protocol, progressive=progressive)


class InformationTests(StandardExperiment):
    def test_only_a_delivered_queue_bit_separates_the_states_at_the_decision(self):
        def seen(protocol, state):
            view = decision_view(STANDARD, state, protocol)
            self.assertEqual((view.node, view.now_us), ("sensor", 2))
            return [(r.received_us, r.notice.kind, r.notice.source_us, r.notice.symbol) for r in view.receipts]

        for state in ("early", "late"):
            self.assertEqual(seen(SILENT, state), [])
            self.assertEqual(seen(FILLER, state), [(2, NoticeKind.QUEUE_FEEDBACK, 0, 0)])
        self.assertEqual(seen(QUEUE_BIT, "early"), [(2, NoticeKind.QUEUE_FEEDBACK, 0, 0)])
        self.assertEqual(seen(QUEUE_BIT, "late"), [(2, NoticeKind.QUEUE_FEEDBACK, 0, 1)])

    def test_cells_enumerate_every_map_from_information_sets_to_legal_actions(self):
        for calendar, progressive, protocol in product(SIX_CELLS, (False, True), Protocol):
            cell = self.cell(calendar, progressive, protocol)
            sets = 2 if protocol is QUEUE_BIT else 1
            actions = 3 if progressive else 2
            with self.subTest(calendar=calendar, progressive=progressive, protocol=protocol):
                self.assertEqual([s.states for s in cell.information_sets],
                                 [("early",), ("late",)] if sets == 2 else [("early", "late")])
                self.assertEqual(len(cell.policies), actions ** sets)
                self.assertEqual(len({e.policy.actions for e in cell.policies}), actions ** sets)
                for entry in cell.policies:
                    for run in entry.runs:
                        self.assertEqual(run.legal_actions, (FAST, PRECISE, REFINE)[:actions])
                        self.assertEqual(run.action, entry.policy.act(run.view))

    def test_states_with_equal_views_always_take_the_same_action(self):
        for calendar, progressive, protocol in product(SIX_CELLS, (False, True), (SILENT, FILLER)):
            for entry in self.cell(calendar, progressive, protocol).policies:
                early, late = entry.runs
                self.assertEqual(early.view, late.view)
                self.assertEqual(early.action, late.action)

    def test_a_policy_cannot_act_on_a_view_outside_its_table(self):
        informed = self.cell((5, 10), False, QUEUE_BIT).witness.policy
        with self.assertRaisesRegex(ValueError, "outside every information set"):
            simulate(STANDARD, "late", SILENT, informed, (5, 10), progressive=False)
        with self.assertRaisesRegex(ValueError, "not a legal action"):
            simulate(STANDARD, "early", SILENT, Policy(((decision_view(STANDARD, "early", SILENT), REFINE),)),
                     (5, 10), progressive=False)


class HandValueTests(StandardExperiment):
    def test_every_run_matches_the_hand_delivery_table(self):
        for calendar, progressive, protocol in product(SIX_CELLS, (False, True), Protocol):
            for entry in self.cell(calendar, progressive, protocol).policies:
                for run in entry.runs:
                    sent = sensing_frame(run)
                    delivered, label = HAND_DELIVERY[run.state, protocol is not SILENT][run.action]
                    held = [VARIANCE[label] if delivered <= tick else F(1) for tick in calendar]
                    with self.subTest(calendar=calendar, protocol=protocol, state=run.state, action=run.action):
                        self.assertEqual((sent.delivered_us, sent.content), (delivered, label))
                        self.assertEqual([t.at_us for t in run.ticks], list(calendar))
                        self.assertEqual([t.held_variance for t in run.ticks], held)
                        self.assertEqual(run.loss, sum(held))
                        for tick in run.ticks:
                            self.assertEqual("obs" in tick.available, delivered <= tick.at_us)

    def test_six_cells_per_calendar_match_the_hand_optima_and_tie_sets(self):
        for calendar, cells in SIX_CELLS.items():
            for (progressive, protocol), value in cells.items():
                cell = self.cell(calendar, progressive, protocol)
                with self.subTest(calendar=calendar, progressive=progressive, protocol=protocol):
                    self.assertEqual(cell.optimal_loss, value)
                    self.assertEqual({e.policy.actions for e in cell.optimal},
                                     OPTIMAL_MAPS[calendar][progressive, protocol])
                    self.assertEqual(cell.witness, cell.optimal[0])

    def test_cost_information_and_net_gain_per_calendar(self):
        for calendar, expected in COMPARISONS.items():
            result = self.results[calendar]
            for progressive, values in expected.items():
                c = result.comparison(progressive=progressive)
                with self.subTest(calendar=calendar, progressive=progressive):
                    self.assertEqual((c.broadcast_cost, c.information_gain, c.net_gain, c.optional_value), values)
                    self.assertEqual(c.net_gain, c.information_gain - c.broadcast_cost)
                    self.assertEqual(c.optional_loss, min(c.silent, c.queue_bit))
            self.assertEqual(result.interaction, expected[False][3] - expected[True][3])


class TrajectoryTests(StandardExperiment):
    def runs(self, calendar, progressive, protocol, actions):
        for entry in self.cell(calendar, progressive, protocol).policies:
            if entry.policy.actions == actions:
                return {run.state: run for run in entry.runs}
        raise AssertionError(actions)

    def test_minimal_trajectories_behind_the_negative_net_gain(self):
        # Calendar (5, 8): the broadcast pushes the late frame from 8 to 10, past the last tick, so no
        # action can reach it and the queue bit has nothing left to inform.
        for actions in ((FAST,), (PRECISE,)):
            silent = self.runs((5, 8), False, SILENT, actions)["late"]
            paid = self.runs((5, 8), False, FILLER, actions)["late"]
            self.assertEqual(intervals(silent), {"bg": (0, 6), "obs": (6, 8)})
            self.assertEqual(intervals(paid), {"fb": (0, 2), "bg": (2, 8), "obs": (8, 10)})
            self.assertEqual((accounts(silent.ledger), accounts(paid.ledger)), ((8, 0, 0, 0, 0), (6, 2, 0, 0, 0)))
            self.assertEqual(paid.loss, 2)
        early = self.runs((5, 8), False, FILLER, (FAST,))["early"]
        self.assertEqual(intervals(early), {"fb": (0, 2), "obs": (3, 5)})
        self.assertEqual(accounts(early.ledger), (2, 2, 0, 0, 4))

    def test_minimal_trajectories_behind_the_free_broadcast_and_its_information_gain(self):
        # Calendar (5, 10): the delayed late frame still reaches tick 10 and the broadcast used idle
        # airtime in the early state, so only the content matters.
        informed = self.runs((5, 10), False, QUEUE_BIT, (FAST, PRECISE))
        self.assertEqual(intervals(informed["early"]), {"fb": (0, 2), "obs": (3, 5)})
        self.assertEqual(intervals(informed["late"]), {"fb": (0, 2), "bg": (2, 8), "obs": (8, 10)})
        self.assertEqual([run.loss for run in informed.values()], [F(1), F(5, 4)])
        self.assertEqual(accounts(informed["late"].ledger), (8, 2, 0, 0, 0))
        self.assertEqual(accounts(self.runs((5, 10), False, SILENT, (PRECISE,))["late"].ledger), (8, 0, 0, 0, 2))

    def test_every_event_records_the_phase_that_executed_it(self):
        expected = {"register": Phase.SAMPLE, "start": Phase.DISPATCH, "complete": Phase.COMPLETE,
                    "deliver": Phase.DELIVER, "replace": Phase.SAMPLE, "keep": Phase.SAMPLE}
        seen = set()
        for calendar, progressive, protocol in product(SIX_CELLS, (False, True), Protocol):
            for entry in self.cell(calendar, progressive, protocol).policies:
                for run in entry.runs:
                    for event in run.events:
                        self.assertIs(event.phase, expected[event.event], (run.state, event))
                        seen.add(event.event)
        self.assertEqual(seen, set(expected))

    def test_progressive_frame_keeps_its_slot_and_adapts_without_feedback(self):
        runs = self.runs((5, 10), True, SILENT, (REFINE,))
        late = sensing_frame(runs["late"])
        self.assertEqual((late.frame.content, late.content, late.replacements), ("fast", "precise", ((5, "precise"),)))
        self.assertEqual((late.registered_us, late.start_us), (3, 6))
        early = sensing_frame(runs["early"])
        self.assertEqual((early.content, early.start_us, early.replacements), ("fast", 3, ()))
        self.assertIn(("keep", 5), [(e.event, e.at_us) for e in runs["early"].events if e.frame_id == "obs"])

    def test_fixed_actions_give_equal_cost_payloads_equal_airtime(self):
        for calendar, progressive in product(SIX_CELLS, (False, True)):
            filler = {e.policy.actions[0]: e for e in self.cell(calendar, progressive, FILLER).policies}
            for entry in self.cell(calendar, progressive, QUEUE_BIT).policies:
                actions = entry.policy.actions
                if actions[0] != actions[1]:
                    continue
                for informed, blind in zip(entry.runs, filler[actions[0]].runs):
                    timing = lambda run: [(r.frame.frame_id, r.registered_us, r.start_us, r.end_us, r.delivered_us)
                                          for r in run.frames]
                    self.assertEqual(timing(informed), timing(blind))
                    self.assertEqual(informed.ledger, blind.ledger)
                    symbols = [r.wire_symbol for r in informed.frames if r.frame.frame_id == "fb"]
                    self.assertEqual(symbols, [int(informed.state == "late")])
        # Acting on the bit changes the data queue: the late frame now joins at 5 with the precise result.
        fixed = sensing_frame(self.runs((5, 10), False, QUEUE_BIT, (FAST, FAST))["late"])
        changed = sensing_frame(self.runs((5, 10), False, QUEUE_BIT, (FAST, PRECISE))["late"])
        self.assertEqual((fixed.registered_us, fixed.start_us, fixed.content), (3, 8, "fast"))
        self.assertEqual((changed.registered_us, changed.start_us, changed.content), (5, 8, "precise"))

    def test_second_tick_sweep_locates_where_the_broadcast_turns_free(self):
        # The late frame arrives at 8 in silence and at 10 behind the broadcast. A second tick before 8
        # misses both, one in [8, 10) is lost only to the broadcast, and one from 10 on catches both.
        results = run_experiment(scenario(calendars=tuple((5, second) for second in range(6, 13))))
        for result in results:
            second = result.calendar[1]
            for progressive in (False, True):
                c = result.comparison(progressive=progressive)
                if second < 8:
                    expected = (F(3, 2), F(3, 2), F(3, 2))
                elif second < 10:
                    expected = (F(9, 8) if progressive else F(5, 4), F(3, 2), F(3, 2))
                else:
                    expected = (F(9, 8), F(9, 8), F(9, 8)) if progressive else (F(5, 4), F(5, 4), F(9, 8))
                with self.subTest(second=second, progressive=progressive):
                    self.assertEqual((c.silent, c.uninformative, c.queue_bit), expected)
                    self.assertEqual(c.information_gain, F(1, 8) if second >= 10 and not progressive else F(0))

    def test_refinement_cost_is_charged_to_progressive_runs_only(self):
        costly = scenario(costs=(F(1, 12), F(1, 6)), calendars=((5, 10),))
        cell = solve_cell(costly, QUEUE_BIT, progressive=True, calendar=(5, 10))
        for entry in cell.policies:
            for run in entry.runs:
                expected = {"early": F(1, 12), "late": F(1, 6)}[run.state] if run.action is REFINE else F(0)
                self.assertEqual(run.refinement_cost, expected)
                self.assertEqual(run.loss, sum(t.loss for t in run.ticks) + expected)
        self.assertEqual({e.policy.actions for e in cell.optimal}, {(FAST, PRECISE)})


class ReferenceCrossCheckTests(unittest.TestCase):
    """Where the channel timing reproduces the REF-001 convention, both solvers must agree.

    With calendar (5, 10) the early state's fast result reaches the first tick and every late
    delivery reaches only the second, with or without the broadcast; silence keeps that timing at
    (5, 8) too. Paid broadcasts at (5, 8) are checked against the late state's missed ticks.
    """

    def test_conditional_losses_and_optima_agree_with_the_two_tick_enumerator(self):
        grid = product((F(0), F(1, 3), F(1, 2), F(1)),
                       ((F(1), F(1, 2), F(1, 4)), (F(1), F(1, 2), F(1, 2)), (F(2), F(1), F(0))),
                       ((F(1), F(1)), (F(1, 8), F(1)), (F(2), F(1, 3))),
                       ((F(0), F(0)), (F(1, 12), F(1, 6)), (F(1, 4), F(0))))
        checked = 0
        for p, (prior, fast, precise), (w1, w2), (k_early, k_late) in grid:
            case = scenario(p, prior, fast, precise, (w1, w2), (k_early, k_late))
            problem = TwoTickProblem(p, prior, fast, precise, w1, w2, k_early, k_late)
            for calendar, progressive, protocol in product(case.calendars, (False, True), Protocol):
                cell = solve_cell(case, protocol, progressive=progressive, calendar=calendar)
                reference_timing = calendar == (5, 10) or protocol is SILENT
                for entry in cell.policies:
                    for run in entry.runs:
                        state = QueueState.EARLY if run.state == "early" else QueueState.LATE
                        if reference_timing or state is QueueState.EARLY:
                            expected = two_tick_run(problem, state, run.action).loss
                        else:
                            expected = (w1 + w2) * prior + (k_late if run.action is REFINE else 0)
                        self.assertEqual(run.loss, expected, (case, calendar, protocol, run.state, run.action))
                if reference_timing:
                    views = FREE_CURRENT_QUEUE if protocol is QUEUE_BIT else NO_ADVANCE_FEEDBACK
                    oracle = two_tick_solve(problem, views, progressive=progressive)
                    self.assertEqual(cell.optimal_loss, oracle.optimal_loss)
                    self.assertEqual({e.policy.actions for e in cell.optimal},
                                     {e.policy.actions for e in oracle.optimal})
                checked += 1
        self.assertEqual(checked, 4 * 3 * 3 * 3 * 2 * 2 * 3)


class ScenarioValidationTests(unittest.TestCase):
    def test_rejects_inconsistent_scenarios(self):
        background = STANDARD.states[1].background
        for build in (
            lambda: scenario(p=F(3, 2)),
            lambda: scenario(calendars=((8, 5),)),
            lambda: scenario(calendars=((5, 8, 10),)),
            lambda: scenario(calendars=((5, 13),)),
            lambda: scenario(weights=(F(1), F(0))),
            lambda: scenario(fast=F(2)),
            lambda: scenario(costs=(F(-1), F(0))),
            lambda: Broadcast("fb", "arbiter", ("sensor",), 0, 1, 0, 0),
            lambda: Broadcast("fb", "arbiter", ("sensor",), 0, 1, 1, 256),
            lambda: Sensor("sensor", "follower", "obs", 1, 0, 2, 3, 5),
            lambda: Sensor("sensor", "follower", "obs", 1, 1, 3, 3, 5),
            lambda: Sensor("sensor", "follower", "obs", 1, 1, 2, 5, 3),
            lambda: HiddenState("late", F(1, 2), list(background), F(0)),
            lambda: HiddenState("late", 0.5, background, F(0)),
            lambda: Scenario(STANDARD.physical, (STANDARD.states[0], STANDARD.states[0]), STANDARD.broadcast,
                             STANDARD.sensor, STANDARD.estimation, STANDARD.calendars, 12),
            lambda: Scenario(STANDARD.physical, (HiddenState("early", F(1), (Frame(
                "obs", FrameKind.DATA, "x", ("y",), 0, 1, 1),), F(0)),), STANDARD.broadcast, STANDARD.sensor,
                STANDARD.estimation, STANDARD.calendars, 12),
            lambda: Scenario(STANDARD.physical, STANDARD.states, STANDARD.broadcast, STANDARD.sensor,
                             STANDARD.estimation, STANDARD.calendars, 1),
        ):
            with self.assertRaises(ValueError):
                build()
        with self.assertRaises(ValueError):
            simulate(STANDARD, "late", SILENT, Policy(()), (5, 9), progressive=False)
        with self.assertRaises(TypeError):
            simulate(STANDARD, "late", SILENT, Policy(()), (5, 8), progressive=1)


if __name__ == "__main__":
    unittest.main()
