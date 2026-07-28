"""STUDY-004's additions to the closed loop: the linear policy, the broadcast age and the processor job log."""

from __future__ import annotations

import unittest
from dataclasses import replace

from autonomy_lab import study3 as s3
from autonomy_lab.enumeration import Action
from autonomy_lab.fleet import (LocalView, Method, Policy, linear_tokens, make_scenario, rich_features,
                                run_episode)
from autonomy_lab.study import BASE, condition_config, method_from_dict

PROFILE = s3.load_profile(s3.PROFILE_PATH)


def view(group: int = 0, symbol: int | None = None, *, dark: bool = False, backlog: int = 0) -> LocalView:
    feedback = None if symbol is None else (symbol, 99_000, 99_100)
    return LocalView(100_000, dark, (248,) * 8, feedback, backlog, None, group, "", 98_000, 97_000, False, False,
                     False)


def linear(weights, *, margin: float = 0.0, split: str = "", interactions=(), cuts=(), base=Action.PRECISE):
    return Policy("linear", threshold=margin, high=base, split=split, history_cuts=cuts, interactions=interactions,
                  weights=tuple((name, intercept, tuple(table.items())) for name, intercept, table in weights))


class LinearPolicyTests(unittest.TestCase):
    def test_the_lowest_score_below_the_margin_wins_and_otherwise_the_base_action(self):
        policy = linear([("fast", -1.0, {"g1": 2.0})])
        self.assertIs(policy.decide(view(0), False), Action.FAST)       # score -1 < 0
        self.assertIs(policy.decide(view(1), False), Action.PRECISE)    # score +1
        guarded = replace(policy, threshold=1.5)
        self.assertIs(guarded.decide(view(0), False), Action.PRECISE)   # -1 is not below -1.5

    def test_ties_go_to_the_earlier_alternative_and_dark_frames_stay_precise(self):
        policy = linear([("fast", -1.0, {}), ("progressive", -1.0, {})])
        self.assertIs(policy.decide(view(0), True), Action.FAST)
        self.assertIs(policy.decide(view(0, dark=True), True), Action.PRECISE)
        policy = linear([("progressive", -2.0, {}), ("fast", -1.0, {})])
        self.assertIs(policy.decide(view(0), True), Action.PROGRESSIVE)
        self.assertIs(policy.decide(view(0), False), Action.FAST)       # no refinement in an exclusive arm

    def test_the_symbol_and_its_interactions_are_tokens(self):
        cuts = (("cpu_backlog_us", (1.0,)),)
        tokens = linear_tokens(view(2, 1, backlog=5), cuts, "symbol", ("group",))
        self.assertEqual(tokens, ["g2", "cpu_backlog_us:1", "symbol:1", "symbol:1&g2"])
        self.assertEqual(linear_tokens(view(2), cuts, "symbol", ("group",))[2:], ["symbol:none", "symbol:none&g2"])
        policy = linear([("fast", 0.5, {"symbol:0&g2": -1.0})], split="symbol", interactions=("group",), cuts=cuts)
        self.assertIs(policy.decide(view(2, 0), False), Action.FAST)
        self.assertIs(policy.decide(view(2, 2), False), Action.PRECISE)
        self.assertIs(policy.decide(view(1, 0), False), Action.PRECISE)

    def test_the_broadcast_age_is_the_time_since_its_delivery(self):
        self.assertEqual(rich_features(view(0, 1))["feedback_age_us"], 900)
        self.assertIsNone(rich_features(view(0))["feedback_age_us"])

    def test_a_linear_method_survives_its_description(self):
        policy = linear([("fast", -0.25, {"g0": 0.5, "symbol:2": -0.125})], margin=0.01, split="symbol",
                        interactions=("feedback_age_us",), cuts=(("feedback_age_us", (1000.0, 5000.0)),))
        method = Method("m", False, "quantized", policy, (2232, 6736))
        self.assertEqual(method_from_dict(method.describe()), method)

    def test_malformed_linear_policies_are_refused(self):
        with self.assertRaises(ValueError):
            linear([("precise", 0.0, {})])                          # the base action is not an alternative
        with self.assertRaises(ValueError):
            linear([("fast", 0.0, {})], interactions=("group",))     # interactions need the symbol
        with self.assertRaises(ValueError):
            linear([("fast", 0.0, {})], cuts=(("light", (1.0,)),))   # not a legal feature
        with self.assertRaises(ValueError):
            Policy("fixed", weights=(("fast", 0.0, ()),))
        with self.assertRaises(ValueError):
            linear([("fast", 0.0, {})], margin=-1.0)


class ProcessorLogTests(unittest.TestCase):
    def test_the_log_records_every_frame_and_the_processor_schedule_without_changing_the_run(self):
        config = replace(condition_config(BASE, s3.condition_spec(0.65, 8)), ticks=90)
        scenario = make_scenario(config, "test-study004-log", "c", 0)
        method = Method("always_progressive", True, "silent", Policy("fixed", low=Action.PROGRESSIVE))
        plain = run_episode(config, scenario, method, PROFILE)
        logged = run_episode(config, scenario, method, PROFILE, cpu_log=True)
        self.assertEqual((plain.cost, plain.counts, plain.ledger), (logged.cost, logged.counts, logged.ledger))
        self.assertEqual(len(logged.cpu_log), config.groups * config.ticks)
        for group in range(config.groups):
            frames = [f for f in logged.cpu_log if f["group"] == group]
            self.assertEqual([f["tick"] for f in frames], list(range(config.ticks)))
            jobs = [job for f in frames for job in f["jobs"]]
            jobs.sort(key=lambda job: job["start_us"])
            for job in jobs:
                self.assertGreaterEqual(job["start_us"], job["submit_us"])
            for before, after in zip(jobs, jobs[1:]):
                self.assertGreaterEqual(after["start_us"], before["start_us"] + before["duration_us"])
            busy = sum(job["duration_us"] for job in jobs)
            self.assertEqual(busy, sum(f["service_us"]["fast"] + (0 if f["coarse_fails"] else f["service_us"]["refine"])
                                       if not f["dark"] else f["service_us"]["precise"]
                                       for f in frames if f["action"] is not None))
            for f in frames:
                kinds = [job["kind"] for job in f["jobs"]]
                if f["action"] is None:
                    self.assertEqual(kinds, [])
                elif f["dark"]:
                    self.assertEqual(kinds, ["precise"])
                else:
                    self.assertEqual(kinds, ["fast"] if f["coarse_fails"] else ["fast", "refine"])


if __name__ == "__main__":
    unittest.main()
