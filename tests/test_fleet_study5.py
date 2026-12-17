"""STUDY-005's sending calendars, masked deliveries and the four worlds of one opportunity (decision 0007)."""

from __future__ import annotations

import unittest
from dataclasses import replace

from autonomy_lab import study3 as s3
from autonomy_lab import study4 as s4
from autonomy_lab.enumeration import Action
from autonomy_lab.fleet import (Method, Policy, calendar_uniform, make_scenario, periodic_on, run_episode)

PROFILE = s3.load_profile(s3.PROFILE_PATH)
C = s4.condition("mechanism")
CONFIG = replace(C["config"], ticks=120)
THRESHOLDS = tuple(C["thresholds_us"])
SCENARIO = make_scenario(CONFIG, "test-study005", C["name"], 3)
PRECISE = Policy("fixed", low=Action.PRECISE)
# Reads the latest symbol: fast on 0, progressive on 1, precise on 2 or before any message.
CODER = Policy("coder", low=Action.PRECISE)


def run(feedback: str, p=None, policy=PRECISE, **options):
    calendar = () if p is None else ("bernoulli", p)
    method = Method("m", True, feedback, policy, THRESHOLDS if feedback != "silent" else (), calendar=calendar)
    return run_episode(CONFIG, SCENARIO, method, PROFILE, **options)


def outcome(result):
    return result.cost, result.group_costs, result.counts, result.ledger, result.metrics


class CalendarTests(unittest.TestCase):
    def test_p_one_is_the_full_broadcast_and_p_zero_the_silent_channel(self):
        self.assertEqual(outcome(run("quantized", 1.0, CODER)), outcome(run("quantized", None, CODER)))
        silent, zero = run("silent", None, CODER), run("quantized", 0.0, CODER)
        self.assertEqual(outcome(zero), outcome(silent))
        self.assertEqual(zero.ledger["feedback"], 0)

    def test_switches_are_nested_across_p_and_only_opened_opportunities_take_airtime(self):
        quarter = run("quantized", 0.25, CODER, feedback_log=True).feedback_log
        half = run("quantized", 0.5, CODER, feedback_log=True).feedback_log
        self.assertLess(quarter["opened"], half["opened"])
        u = [calendar_uniform(SCENARIO.namespace, SCENARIO.condition, SCENARIO.episode, g, k)
             for g in range(CONFIG.groups) for k in range(CONFIG.ticks)]
        self.assertEqual(quarter["opened"], sum(x < 0.25 for x in u))
        self.assertEqual(half["opened"], sum(x < 0.5 for x in u))
        # The airtime of a broadcast is fixed; only opened ones are charged, over the whole run.
        full = run("quantized", 1.0, PRECISE, feedback_log=True)
        per_frame = full.ledger["feedback"] / full.feedback_log["opened"] if full.feedback_log["opened"] else 0
        self.assertGreater(per_frame, 0)

    def test_the_calendar_leaves_the_exogenous_scenario_alone(self):
        again = make_scenario(CONFIG, "test-study005", C["name"], 3)
        self.assertEqual(again, SCENARIO)
        precise_quarter = run("quantized", 0.25, PRECISE)
        precise_half = run("quantized", 0.5, PRECISE)
        self.assertLess(precise_quarter.ledger["feedback"], precise_half.ledger["feedback"])

    def test_the_periodic_calendar_keeps_its_share_and_spreads_the_groups(self):
        for p in (1 / 8, 1 / 4, 1 / 2, 3 / 4):
            for g in range(3):
                opened = sum(periodic_on(p, g, k, 3) for k in range(400))
                self.assertLessEqual(abs(opened - 400 * p), 1)
        firsts = [next(k for k in range(8) if periodic_on(0.25, g, k, 3)) for g in range(3)]
        self.assertEqual(len(set(firsts)), 3)


class DeliveryTests(unittest.TestCase):
    def test_masked_broadcasts_cost_the_same_and_never_reach_the_leader(self):
        masked = run("masked", 0.5, PRECISE, record=True)
        quantized = run("quantized", 0.5, PRECISE)
        self.assertEqual(masked.ledger["feedback"], quantized.ledger["feedback"])
        self.assertTrue(all(d.get("view", {}).get("feedback") is None for d in masked.decisions if not d["skipped"]))
        # A rule that ignores every message runs the same under the masked, null and quantized broadcasts.
        null = run("uninformative", 0.5, PRECISE)
        self.assertEqual(outcome(masked), outcome(quantized))
        self.assertEqual(outcome(null), outcome(quantized))

    def test_ignored_messages_preserve_physical_trajectories(self):
        def physical(mode):
            episode = run(mode, 0.25, PRECISE, trace=True, record=True)
            trace = episode.trace
            for frame in trace["frames"]:
                frame.pop("wire_symbol")
            for row in trace["rows"]:
                if row.get("view"):
                    row["view"].pop("feedback")
            return trace, episode.stage_costs

        reference = physical("masked")
        self.assertEqual(reference, physical("quantized"))
        self.assertEqual(reference, physical("uninformative"))

    def test_the_four_worlds_share_their_prefix_and_differ_as_specified(self):
        # An opportunity whose successor is closed, so that the next decision reads what it delivered.
        u = lambda g, k: calendar_uniform(SCENARIO.namespace, SCENARIO.condition, SCENARIO.episode, g, k)
        group, tick = next((0, k) for k in range(60, 110) if u(0, k + 1) >= 0.5 and u(0, k + 2) >= 0.5)
        at_us = CONFIG.sample_us(group, tick) - CONFIG.feedback_lead_us
        worlds = {w: run("quantized", 0.5, CODER, record=True, feedback_log=True,
                         opportunity={"group": group, "tick": tick, "world": w}) for w in ("off", "on", "mask", "constant")}
        prefix = lambda r: [d for d in r.decisions if d["sample_us"] < at_us]
        for w in worlds.values():
            self.assertEqual(prefix(w), prefix(worlds["on"]))
        self.assertEqual(worlds["off"].feedback_log["opened"] + 1, worlds["on"].feedback_log["opened"])
        self.assertEqual(worlds["mask"].ledger["feedback"], worlds["on"].ledger["feedback"])
        self.assertEqual(worlds["mask"].feedback_log["masked"], 1)

        def at(result, k):
            return next(d for d in result.decisions if (d["group"], d["tick"]) == (group, k))

        # The first decision of the group that reads the opened broadcast in the world where it is delivered.
        on = next(d for d in worlds["on"].decisions if d["group"] == group and not d["skipped"]
                  and d["view"]["feedback"] and at_us <= d["view"]["feedback"][1] < at_us + CONFIG.period_us)
        mask, constant = at(worlds["mask"], on["tick"]), at(worlds["constant"], on["tick"])
        before = [d for d in worlds["on"].decisions if d["group"] == group and d["sample_us"] < at_us
                  and not d["skipped"]][-1]
        # The masked world keeps the earlier symbol with its own delivery time: nothing is cleared or renewed.
        self.assertIsNotNone(before["view"]["feedback"])
        self.assertEqual(mask["view"]["feedback"], before["view"]["feedback"])
        # The constant world delivers 0 at the same time as the real symbol.
        self.assertEqual(constant["view"]["feedback"][0], 0)
        self.assertEqual(constant["view"]["feedback"][1:], on["view"]["feedback"][1:])

    def test_unknown_worlds_and_silent_opportunities_are_refused(self):
        with self.assertRaises(ValueError):
            run("quantized", 0.5, CODER, opportunity={"group": 0, "tick": 5, "world": "fresh"})
        with self.assertRaises(ValueError):
            run("silent", None, CODER, opportunity={"group": 0, "tick": 5, "world": "on"})
        with self.assertRaises(ValueError):
            Method("m", True, "silent", PRECISE, calendar=("bernoulli", 0.5))
        with self.assertRaises(ValueError):
            Method("m", True, "quantized", PRECISE, THRESHOLDS, calendar=("bernoulli", 1.5))

    def test_ages_tell_none_constant_and_stale_apart(self):
        never = run("quantized", 0.0, CODER, feedback_log=True).feedback_log
        self.assertEqual(set(never["decisions"]), {"none"})
        sparse = run("quantized", 0.125, CODER, feedback_log=True).feedback_log
        self.assertGreater(sparse["decisions"].get("6", 0), 0)            # symbols at least 40 ms old
        self.assertGreater(sparse["decisions"].get("0", 0), 0)            # fresh ones
        null = run("uninformative", 1.0, CODER, record=True)
        received = [d["view"]["feedback"] for d in null.decisions if not d["skipped"] and d["view"]["feedback"]]
        self.assertTrue(received and all(f[0] == 0 for f in received))


if __name__ == "__main__":
    unittest.main()
