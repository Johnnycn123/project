"""Conditional replay in the closed loop: forced decisions, early stops, decision records, redrawn background."""

import json
import math
import unittest
from dataclasses import replace
from pathlib import Path

from autonomy_lab import fleet as f
from autonomy_lab.calibration import ServiceProfile
from autonomy_lab.enumeration import Action
from autonomy_lab.numeric import reproduces
from autonomy_lab.study import config_for

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ServiceProfile(json.loads((ROOT / "studies" / "study_001" / "calibration" / "profile.json").read_text(
    encoding="utf-8")))
SILENT = f.Method("silent", False, "silent", f.Policy("history", threshold=0))
SLOW = f.FleetConfig(groups=3, ticks=60, warmup_ticks=10, cpu_scale=8.0)


def eligible(result, after_tick=0):
    return [d for d in result.decisions if not d["skipped"] and not d["dark"] and d["tick"] >= after_tick]


def without_flag(decisions):
    return [{k: v for k, v in d.items() if k != "forced"} for d in decisions]


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = f.make_scenario(SLOW, "test", "replay", 0)
        cls.base = f.run_episode(SLOW, cls.scenario, SILENT, PROFILE, record=True)

    def test_recording_changes_nothing_and_a_replay_is_identical(self):
        plain = f.run_episode(SLOW, self.scenario, SILENT, PROFILE)
        again = f.run_episode(SLOW, self.scenario, SILENT, PROFILE, record=True)
        self.assertEqual((plain.cost, plain.counts, plain.metrics, plain.ledger),
                         (self.base.cost, self.base.counts, self.base.metrics, self.base.ledger))
        self.assertIsNone(plain.decisions)
        self.assertEqual((again.decisions, again.stage_costs), (self.base.decisions, self.base.stage_costs))
        self.assertEqual(len(self.base.decisions), SLOW.groups * SLOW.ticks)
        self.assertEqual([len(c) for c in self.base.stage_costs], [SLOW.ticks - SLOW.warmup_ticks] * SLOW.groups)

    def test_forcing_the_baseline_action_leaves_the_episode_unchanged(self):
        target = eligible(self.base, 20)[0]
        same = f.run_episode(SLOW, self.scenario, SILENT, PROFILE, record=True,
                             forced={(target["group"], target["tick"]): Action.PRECISE})
        self.assertEqual(same.stage_costs, self.base.stage_costs)
        self.assertEqual(without_flag(same.decisions), without_flag(self.base.decisions))
        self.assertEqual([(d["group"], d["tick"]) for d in same.decisions if d["forced"]],
                         [(target["group"], target["tick"])])

    def test_a_forced_branch_differs_only_from_the_forced_decision_on(self):
        target = eligible(self.base, 20)[3]
        key = (target["group"], target["tick"])
        fast = f.run_episode(SLOW, self.scenario, SILENT, PROFILE, record=True, forced={key: Action.FAST})
        at = next(i for i, d in enumerate(fast.decisions) if (d["group"], d["tick"]) == key)
        # Everything before the decision, and the view at it, is the baseline's; only the action differs.
        self.assertEqual(fast.decisions[:at], self.base.decisions[:at])
        forced, original = fast.decisions[at], self.base.decisions[at]
        self.assertEqual((forced["view"], forced["history"], forced["backlog"]),
                         (original["view"], original["history"], original["backlog"]))
        self.assertEqual((original["action"], forced["action"], forced["forced"]), ("precise", "fast", True))
        # Every later decision follows the policy: nothing else is forced.
        later = fast.decisions[at + 1:]
        self.assertTrue(all(not d["forced"] for d in later))
        self.assertTrue(all(d["action"] == "precise" for d in later if not d["skipped"]))
        # Control before the result can be used is identical; the branches may diverge afterwards.
        first = target["tick"] + 1 - SLOW.warmup_ticks
        self.assertEqual([c[:first] for c in fast.stage_costs], [c[:first] for c in self.base.stage_costs])
        self.assertNotEqual(fast.stage_costs, self.base.stage_costs)

    def test_a_stopped_run_is_the_prefix_of_the_full_run(self):
        stopped = f.run_episode(SLOW, self.scenario, SILENT, PROFILE, record=True, stop_tick=35)
        self.assertEqual(stopped.stage_costs, tuple(c[:35 - SLOW.warmup_ticks] for c in self.base.stage_costs))
        self.assertEqual(stopped.decisions, tuple(d for d in self.base.decisions if d["tick"] < 35))
        with self.assertRaises(ValueError):
            f.run_episode(SLOW, self.scenario, SILENT, PROFILE, stop_tick=SLOW.warmup_ticks)

    def test_redrawing_the_unseen_background_keeps_the_leaders_whole_history(self):
        target = eligible(self.base, 20)[5]
        last = target["history"]["last_us"]
        backlogs = set()
        for draw in range(6):
            scenario = f.resample_background(SLOW, self.scenario, last, draw)
            self.assertEqual([a for a in scenario.background if a[0] <= last],
                             [a for a in self.scenario.background if a[0] <= last])
            self.assertTrue(all(a[0] > last for a in scenario.background[len([b for b in self.scenario.background
                                                                                   if b[0] <= last]):]))
            run = f.run_episode(SLOW, scenario, SILENT, PROFILE, record=True, stop_tick=target["tick"] + 1)
            decision = next(d for d in run.decisions if (d["group"], d["tick"]) == (target["group"], target["tick"]))
            self.assertEqual((decision["view"], decision["history"]), (target["view"], target["history"]))
            backlogs.add(decision["backlog"]["total_us"])
        self.assertGreater(len(backlogs), 1)
        with self.assertRaisesRegex(ValueError, "Poisson"):
            f.resample_background(replace(SLOW, traffic=f.Traffic("bursty", 0.35)), self.scenario, last, 0)

    def test_the_registration_instant_follows_from_what_the_leader_observed_and_public_timing(self):
        # Decision 0005: a survey field the redraw starts from must name its source. The arbiter registers a
        # request when it has received it: the start of the request on the air, an event the leader observes,
        # plus the request frame's fixed airtime, which is public. So the recorded registration instant is
        # always that sum for the leader's latest request that started on the air before the decision.
        run = f.run_episode(SLOW, self.scenario, SILENT, PROFILE, record=True, trace=True)
        airtime = SLOW.physical.service_us(SLOW.header_bytes, SLOW.request_bytes)
        checked = 0
        for d in run.decisions:
            if d["skipped"]:
                continue
            starts = [t["request_start_us"] for t in run.trace["transactions"]
                      if t["station"] == f"leader{d['group']}" and t["request_start_us"] is not None
                      and t["request_start_us"] + airtime <= d["sample_us"]]
            registered = d["history"]["registered_us"]
            self.assertEqual(registered, max(starts) + airtime if starts else None, (d["group"], d["tick"]))
            checked += registered is not None
        self.assertGreater(checked, 100)

    def test_a_redrawn_arrival_lands_in_the_microsecond_the_natural_stream_gives_it(self):
        # The review's case: the Poisson condition cut to four ticks, the redraw after T = 5000 us and a first
        # exponential gap of 1.25 us. Kept arrivals are those with continuous time below 5001, so the gap
        # starts at 5001 and the arrival belongs to microsecond 5002, as in the natural stream; restarting
        # at 5000 put it in 5001 and doubled the probability of the first new microsecond.
        config = replace(config_for("poisson"), ticks=4, warmup_ticks=1)
        scenario = f.make_scenario(config, "test", "redraw-microsecond", 0)
        payloads = range(config.traffic.payload_min, config.traffic.payload_max + 1)
        rate = config.traffic.load / (sum(f.transaction_airtime(config, b) for b in payloads) / len(payloads))
        kept = [a for a in scenario.background if a[0] <= 5000]
        # The first new microsecond takes exactly the gaps below one microsecond, the natural probability
        # 1 - exp(-rate) of an arrival in [5001, 5002); the next one the gaps from one to two microseconds.
        for gap_us, expected in ((1.25, 5002), (0.25, 5001), (0.999, 5001), (1.001, 5002), (2.0, 5003)):
            with self.subTest(gap_us=gap_us):
                draws = iter([-math.expm1(-rate * gap_us), 0.0, 1 - 1e-15])
                redrawn = f.resample_background(config, scenario, 5000, "case", draw=lambda: next(draws))
                self.assertEqual(list(redrawn.background[:len(kept)]), kept)
                self.assertEqual([a[0] for a in redrawn.background[len(kept):]], [expected])

    def test_a_full_redraw_from_the_registration_keeps_the_view_and_redraws_the_queue_ahead(self):
        # Without a newer request of its own, everything the leader observes after its latest registration was
        # queued by then, so redrawing the world from that instant must leave its whole view unchanged.
        targets = [d for d in eligible(self.base, 20) if not d["view"]["outstanding"]][:3]
        self.assertEqual(len(targets), 3)
        backlogs = set()
        for target in targets:
            group, tick, horizon = target["group"], target["tick"], target["history"]["registered_us"]
            other = (group + 1) % SLOW.groups
            later = -(-(horizon + 1 - SLOW.sample_us(other, 0)) // SLOW.period_us) + 1
            for draw in range(4):
                with self.subTest(group=group, tick=tick, draw=draw):
                    scenario = f.redraw_unseen(SLOW, self.scenario, group, horizon, tick, draw)
                    # The leader's own earlier frames keep their draws; its decided frame and the other groups'
                    # frames after the horizon are drawn afresh.
                    self.assertEqual(scenario.frame_u(group, tick - 1), self.scenario.frame_u(group, tick - 1))
                    self.assertNotEqual(scenario.frame_u(group, tick), self.scenario.frame_u(group, tick))
                    self.assertNotEqual(scenario.frame_u(other, later), self.scenario.frame_u(other, later))
                    self.assertEqual(scenario.disturbance[group][:tick + 1], self.scenario.disturbance[group][:tick + 1])
                    run = f.run_episode(SLOW, scenario, SILENT, PROFILE, record=True, stop_tick=tick + 1)
                    seen = next(d for d in run.decisions if (d["group"], d["tick"]) == (group, tick))
                    self.assertEqual((seen["view"], seen["history"], seen["bin"], seen["dark"]),
                                     (target["view"], target["history"], target["bin"], target["dark"]))
                    backlogs.add(seen["backlog"]["total_us"])
        self.assertGreater(len(backlogs), 2)


class ReviewedCounterfactualTests(unittest.TestCase):
    def test_the_reviewed_single_decision_reproduces_through_forcing(self):
        # STUDY-001's exploration: slow_cpu, scenario review-diagnostic/rank/2, group 1, frame 70 at 705000 us;
        # four 300-byte requests 300 us before the sample stay hidden from the leader. The record was made with
        # Python 3.10 on Windows. Its discrete part must match exactly in any environment; its costs, derived
        # floats, must reproduce by the cross-environment criterion of ``numeric``.
        record = json.loads((ROOT / "studies" / "study_001" / "exploration" / "action_flip.json").read_text(
            encoding="utf-8"))
        config = f.FleetConfig(cpu_scale=8.0)
        original = f.make_scenario(config, "review-diagnostic", "rank", 2)
        at = config.sample_us(1, 70)
        loaded = replace(original, background=tuple(sorted(original.background + tuple(
            (at - 300, 300, f"bg{j}") for j in range(4)))))
        precise = f.Method("single", False, "silent", f.Policy("fixed", low=Action.PRECISE))
        views, signs = set(), []
        for name, scenario in (("original background", original), ("four hidden requests", loaded)):
            runs = {action: f.run_episode(config, scenario, precise, PROFILE, record=True, trace=True,
                                          forced={(1, 70): action})
                    for action in (Action.FAST, Action.PRECISE)}
            for action, run in runs.items():
                recorded = record["runs"][f"{name}/{action.value}"]
                decision = next(d for d in run.decisions if (d["group"], d["tick"]) == (1, 70))
                frame = next(row for row in run.trace["rows"] if (row["group"], row.get("frame")) == (1, 70))
                self.assertEqual((decision["sample_us"], decision["action"]), (at, action.value))
                delivered = None if frame["delivered"] is None else list(frame["delivered"])
                self.assertEqual((frame["bin"], frame["action"], frame["view"], delivered),
                                 (recorded["bin"], recorded["action"], recorded["view"], recorded["delivered"]))
                views.add(json.dumps(decision["view"]) + decision["history"]["digest"])
                self.assertTrue(reproduces(run.cost, recorded["J"]), f"{name}/{action.value}: J {run.cost!r} "
                                f"does not reproduce the recorded {recorded['J']!r}")
            signs.append(runs[Action.FAST].cost - runs[Action.PRECISE].cost)
            # The criterion tells the two branches apart: forcing the other action is a substantive change.
            self.assertFalse(reproduces(runs[Action.FAST].cost, runs[Action.PRECISE].cost))
        self.assertEqual(len(views), 1)
        self.assertGreater(signs[0], 0)
        self.assertLess(signs[1], 0)
        # The recorded differences carry the same signs, far outside the tolerance.
        self.assertGreater(record["runs"]["original background/fast"]["J"]
                           - record["runs"]["original background/precise"]["J"], 1e-4)
        self.assertLess(record["runs"]["four hidden requests/fast"]["J"]
                        - record["runs"]["four hidden requests/precise"]["J"], -1e-4)


if __name__ == "__main__":
    unittest.main()
