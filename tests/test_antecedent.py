"""STUDY-004's test of H2's antecedent: the ratio, the predictors, the shadow processor queue and the probes."""

from __future__ import annotations

import random
import unittest
from dataclasses import replace

from autonomy_lab import antecedent as ante
from autonomy_lab import study3 as s3
from autonomy_lab import study4 as s4
from autonomy_lab import study6 as s6
from autonomy_lab.fleet import make_scenario, run_episode
from autonomy_lab.study import method_from_dict

PROFILE = s3.load_profile(s3.PROFILE_PATH)


def frame(tick, sample, fast=100, refine=500, precise=6000, dark=False, fails=False):
    return {"tick": tick, "sample_us": sample, "dark": dark, "coarse_fails": fails,
            "service_us": {"fast": fast, "refine": refine, "precise": precise}}


class RatioTests(unittest.TestCase):
    def test_the_median_is_study_003s_upper_median(self):
        values = [5, 1, 4, 2, 3, 6]
        self.assertEqual(ante.upper_median(values), s3._quantiles(values)["p50"])

    def test_the_episode_bootstrap_is_reproducible_and_brackets_the_median(self):
        draw = random.Random(1)
        episodes = [[draw.randrange(5000) for _ in range(30)] for _ in range(40)]
        first = ante.bootstrap_median(episodes, 7, 300)
        self.assertEqual(first, ante.bootstrap_median(episodes, 7, 300))
        self.assertLessEqual(first["low"], first["median"])
        self.assertLessEqual(first["median"], first["high"])
        self.assertEqual(first["values"], 1200)

    def test_verdicts_follow_the_interval(self):
        self.assertEqual(ante.band_verdict(0.4, 0.5, (1 / 3, 3)), "covered")
        self.assertEqual(ante.band_verdict(0.30, 0.36, (1 / 3, 3)), "insufficient precision")
        self.assertEqual(ante.band_verdict(0.1, 0.3, (1 / 3, 3)), "not covered")
        self.assertEqual(ante.threshold_verdict(0.02, 0.03, 0.01), "covered")
        self.assertEqual(ante.threshold_verdict(-0.01, 0.005, 0.01), "not covered")
        self.assertEqual(ante.threshold_verdict(0.0, 0.02, 0.01), "insufficient precision")
        self.assertEqual(ante.combine({"a": "covered", "b": "covered"}), "covered")
        self.assertEqual(ante.combine({"a": "covered", "b": "insufficient precision"}), "insufficient precision")
        self.assertEqual(ante.combine({"a": "not covered", "b": "insufficient precision"}), "not covered")


class PredictorTests(unittest.TestCase):
    def test_a_saturated_fit_without_penalty_recovers_the_cell_rates_and_ignores_sample_order(self):
        samples = [(("a",), 1)] * 30 + [(("a",), 0)] * 10 + [(("b",), 1)] * 5 + [(("b",), 0)] * 15
        fit = ante.fit_logistic(samples, 1e-9)
        self.assertAlmostEqual(ante.predict(fit, ("a",)), 0.75, places=6)
        self.assertAlmostEqual(ante.predict(fit, ("b",)), 0.25, places=6)
        shuffled = list(samples)
        random.Random(3).shuffle(shuffled)
        self.assertEqual(ante.fit_logistic(shuffled, 1e-9), fit)

    def test_the_penalty_pulls_a_rare_token_towards_the_pooled_rate(self):
        samples = [(("common",), 1)] * 50 + [(("common",), 0)] * 50 + [(("common", "rare"), 1)] * 3
        loose, tight = ante.fit_logistic(samples, 1e-6), ante.fit_logistic(samples, 10.0)
        self.assertGreater(ante.predict(loose, ("common", "rare")), ante.predict(tight, ("common", "rare")))
        self.assertGreater(ante.predict(tight, ("common", "rare")), 0.5)

    def test_a_symbol_that_carries_the_outcome_covers_predictability_and_noise_does_not(self):
        draw = random.Random(5)

        def rows(episodes, informative):
            out = []
            for e in episodes:
                for t in range(60):
                    symbol = draw.randrange(3)
                    y = int(symbol == 2) if informative else int(draw.random() < 0.4)
                    out.append({"episode": e, "group": t % 3, "tick": t, "smoothed_delay_us": draw.randrange(3000),
                                "last_delay_us": draw.randrange(3000), "cpu_backlog_us": 0,
                                "since_grant_us": draw.randrange(9000), "since_ack_us": draw.randrange(9000),
                                "feedback_age_us": 900, "outstanding": False, "data_started": False, "held": False,
                                "symbol": symbol, "y": y})
            return out

        result = ante.predictability(rows(range(20), True), rows(range(20, 40), True), 1.0, 0.0025, 0.95, 50, 10)
        self.assertEqual(result["verdict"], "covered")
        self.assertGreater(result["contrasts"]["symbol"]["mean"], 0.1)
        self.assertLess(abs(result["contrasts"]["timing"]["mean"]), 0.01)   # a constant age carries nothing
        noise = ante.predictability(rows(range(20), False), rows(range(20, 40), False), 1.0, 0.0025, 0.95, 50, 10)
        self.assertNotEqual(noise["verdict"], "covered")
        thin = ante.predictability(rows(range(20), True), rows(range(20, 22), True), 1.0, 0.0025, 0.95, 50, 10)
        self.assertEqual(thin["verdict"], "insufficient precision")


class ShadowTests(unittest.TestCase):
    def test_a_refinement_running_into_the_next_sample_delays_that_frame(self):
        frames = [frame(0, 0, fast=100, refine=9950), frame(1, 10_000)]
        with_refine = ante.shadow_schedule(frames, 10_000, True)
        without = ante.shadow_schedule(frames, 10_000, False)
        self.assertEqual(with_refine[1]["first_start_us"], 10_050)
        self.assertEqual(without[1]["first_start_us"], 10_000)

    def test_a_refinement_submitted_at_a_decision_instant_goes_first(self):
        frames = [frame(0, 0, fast=10_000, refine=500), frame(1, 10_000)]
        schedule = ante.shadow_schedule(frames, 10_000, True)
        self.assertEqual(schedule[0]["refine_start_us"], 10_000)
        self.assertEqual(schedule[1]["first_start_us"], 10_500)

    def test_a_full_period_of_queued_work_skips_the_frame(self):
        frames = [frame(0, 0, dark=True, precise=21_000), frame(1, 10_000), frame(2, 20_000)]
        schedule = ante.shadow_schedule(frames, 10_000, True)
        self.assertEqual([row["skipped"] for row in schedule], [False, True, False])
        failed = [frame(0, 0, fails=True), frame(1, 10_000)]
        self.assertIsNone(ante.shadow_schedule(failed, 10_000, True)[0]["refine_start_us"])

    def test_the_shadow_reproduces_the_logged_processor_of_a_heavy_run(self):
        config = replace(s4.condition("main")["config"], ticks=150)
        method = method_from_dict(s4.fixed_method("always_progressive", True, "silent", "progressive"))
        totals = {"charged": 0, "waited": 0}
        for episode in range(3):
            scenario = make_scenario(config, "test-study004-shadow", "c", episode)
            result = run_episode(config, scenario, method, PROFILE, cpu_log=True)
            for group in range(config.groups):
                frames = [f for f in result.cpu_log if f["group"] == group]
                counts = ante.crowding(frames, config.period_us, config.warmup_ticks)  # checks the replay
                self.assertLessEqual(counts["crowded"], counts["charged"])
                self.assertLessEqual(counts["skipped_without"], counts["skipped"])
                for key in totals:
                    totals[key] += counts[key]
        self.assertEqual(totals["charged"], 3 * config.groups * (config.ticks - config.warmup_ticks))


class HorizonTests(unittest.TestCase):
    """Decision 0010: a first job ending after the run's last instant never submitted its refinement."""

    @staticmethod
    def logged(fast=200, logged_refine=None):
        jobs = [{"kind": "fast", "submit_us": 0, "start_us": 0, "duration_us": fast}]
        if logged_refine is not None:
            jobs.append({"kind": "refine", "submit_us": fast, "start_us": logged_refine, "duration_us": 500})
        return [{**frame(0, 0, fast=fast), "action": "progressive", "jobs": jobs}]

    def test_a_first_job_ending_after_the_horizon_needs_no_refinement(self):
        frames = self.logged()
        shadow = ante.shadow_schedule(frames, 10_000, True)
        with self.assertRaises(AssertionError):
            ante.check_shadow(frames, shadow)          # STUDY-004's check knows no horizon
        ante.check_shadow(frames, shadow, horizon_us=199)

    def test_a_first_job_ending_exactly_at_the_horizon_still_submits_it(self):
        frames = self.logged()
        shadow = ante.shadow_schedule(frames, 10_000, True)
        with self.assertRaises(AssertionError):
            ante.check_shadow(frames, shadow, horizon_us=200)
        ante.check_shadow(self.logged(logged_refine=200), shadow, horizon_us=200)

    def test_a_slow_processor_run_ending_inside_a_coarse_stage_replays(self):
        config = replace(s6.condition_config_at(32), ticks=120)
        method = method_from_dict(s4.fixed_method("always_progressive", True, "silent", "progressive"))
        scenario = make_scenario(config, "test-study006-horizon", "c", 6)
        result = run_episode(config, scenario, method, PROFILE, cpu_log=True)
        frames = [f for f in result.cpu_log if f["group"] == 1]
        horizon = config.ticks * config.period_us
        shadow = ante.shadow_schedule(frames, config.period_us, True)
        self.assertGreater(shadow[-1]["first_end_us"], horizon)
        self.assertNotIn("refine", [job["kind"] for job in frames[-1]["jobs"]])
        with self.assertRaises(AssertionError):
            ante.crowding(frames, config.period_us, config.warmup_ticks)
        counts = ante.crowding(frames, config.period_us, config.warmup_ticks, horizon)
        self.assertEqual(counts["charged"], config.ticks - config.warmup_ticks)


class ProbeTests(unittest.TestCase):
    def test_the_predict_probe_reads_each_eligible_decision_and_its_delivery(self):
        c = s4.condition("main")
        config = replace(c["config"], ticks=100)
        method = method_from_dict(s4.fixed_method("p", False, "quantized", "precise", c["thresholds_us"]))
        scenario = make_scenario(config, "test-study004-predict", "c", 0)
        result = run_episode(config, scenario, method, PROFILE, record=True, trace=True)
        rows, left = s4.predict_rows(result, config, 0)
        self.assertEqual(len(rows) + sum(left.values()), config.groups * config.ticks)
        self.assertTrue(rows)
        self.assertTrue(all(row["y"] in (0, 1) for row in rows))
        self.assertTrue(any(row["symbol"] is not None for row in rows))
        self.assertEqual(sorted(rows[0]), sorted(["episode", "group", "tick", *ante.H_FEATURES, "feedback_age_us",
                                                  *ante.H_FLAGS, "symbol", "y"]))


if __name__ == "__main__":
    unittest.main()
