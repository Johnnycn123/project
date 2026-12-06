import math
import unittest

from autonomy_lab import stats
from autonomy_lab import study


class StatisticsTests(unittest.TestCase):
    def test_t_quantiles_match_reference_tables(self):
        for df, reference in ((1, 12.7062), (2, 4.3027), (5, 2.5706), (10, 2.2281), (30, 2.0423), (120, 1.9799)):
            with self.subTest(df=df):
                self.assertAlmostEqual(stats.t_quantile(0.975, df), reference, places=3)
        self.assertAlmostEqual(stats.t_quantile(0.025, 10), -2.2281, places=3)
        self.assertAlmostEqual(stats.t_cdf(0.0, 7), 0.5)
        with self.assertRaises(ValueError):
            stats.t_quantile(1.0, 3)

    def test_paired_intervals_use_episode_differences(self):
        interval = stats.mean_interval([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual((interval.n, interval.mean), (5, 3.0))
        self.assertAlmostEqual(interval.sd, math.sqrt(2.5))
        self.assertAlmostEqual(interval.high - interval.mean, 2.7764 * math.sqrt(2.5) / math.sqrt(5), places=3)
        pairs = stats.paired([5.0, 6.0, 7.5], [4.0, 5.5, 6.5])
        self.assertAlmostEqual(pairs.mean, (1.0 + 0.5 + 1.0) / 3)
        with self.assertRaises(ValueError):
            stats.paired([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            stats.mean_interval([1.0])

    def test_episodes_for_a_target_half_width(self):
        n = stats.episodes_for_half_width(1.0, 0.25)
        self.assertLessEqual(stats.t_quantile(0.975, n - 1) / math.sqrt(n), 0.25)
        self.assertGreater(stats.t_quantile(0.975, n - 2) / math.sqrt(n - 1), 0.25)
        self.assertEqual(stats.episodes_for_half_width(1.0, 0.01, cap=50), 50)


class DesignTests(unittest.TestCase):
    def test_every_arm_gets_the_same_tuning_budget_and_its_own_signal(self):
        for arm in study.ARMS:
            options = study.candidates(arm)
            with self.subTest(arm=arm):
                self.assertLessEqual(len(options), 12)
                self.assertEqual({m.name for m in options}, {arm})
                self.assertEqual({m.progressive for m in options}, {arm.startswith("r1")})
                self.assertEqual({m.oracle for m in options}, {arm.endswith("oracle")})
                for method in options:
                    self.assertEqual(study.method_from_dict(method.describe()), method)
        self.assertEqual({m.feedback for m in study.candidates("r0_filler")}, {"uninformative"})
        self.assertEqual({m.feedback for m in study.candidates("r1_oracle")}, {"silent"})
        with self.assertRaises(ValueError):
            study.candidates("r2_magic")

    def test_conditions_change_only_their_declared_factors(self):
        base = study.BASE
        for name, spec in study.CONDITIONS.items():
            config = study.config_for(name)
            with self.subTest(condition=name):
                self.assertEqual((config.traffic.kind, config.traffic.load), (spec["traffic"]["kind"],
                                                                             spec["traffic"]["load"]))
                self.assertEqual(config.cpu_scale, spec.get("cpu_scale", 1.0))
                self.assertEqual((config.groups, config.ticks, config.period_us),
                                 (base.groups, base.ticks, base.period_us))

    def test_contrasts_are_paired_by_episode(self):
        arms = {arm: {e: 1.0 for e in range(3)} for arm in study.ARMS}
        arms["r0_silent"] = {0: 2.0, 1: 3.0, 2: 4.0}
        arms["r0_quantized"] = {0: 1.5, 1: 2.0, 2: 4.5}
        arms["r1_silent"] = {0: 1.0, 1: 1.0, 2: 1.0, 3: 9.0}
        result = study.differences({"poisson": arms})["poisson"]
        self.assertEqual(result["episodes"], [0, 1, 2])
        self.assertEqual(result["contrasts"]["V_exclusive"], [0.5, 1.0, -0.5])
        self.assertEqual(result["contrasts"]["V_progressive"], [0.0, 0.0, 0.0])
        self.assertEqual(result["contrasts"]["interaction"], [0.5, 1.0, -0.5])
        self.assertEqual(result["contrasts"]["refinement_effect_silent"], [1.0, 2.0, 3.0])

    def test_analysis_recomputes_means_and_verdicts_from_episode_records(self):
        records = []
        for episode in range(6):
            for arm in study.ARMS:
                cost = 1.0 + 0.001 * episode + (0.2 if arm == "r0_silent" else 0.0) + (0.01 if "filler" in arm else 0)
                records.append({"condition": "poisson", "episode": episode, "arm": arm, "cost": cost,
                                "metrics": {"rms_position_mm": 1.0, "rms_speed_mm_s": 1.0, "rms_control_mm_s2": 1.0,
                                            "mean_age_us": 1.0, "worst_group_cost": 1.0, "group_failures": 0},
                                "counts": {k: 0 for k in ("missed_ticks", "refine_dropped", "superseded",
                                                          "skipped_cpu", "precise", "progressive", "fast")},
                                "ledger": {"feedback": 10, "window_us": [0, 1000]}})
        protocol = {"metric": {"delta_J": 0.05},
                    "primary": {"allowed_off": {"poisson": {"exclusive": "r0_quantized", "progressive": "r1_silent"}}}}
        result = study.analyze(records, protocol)["conditions"]["poisson"]
        self.assertAlmostEqual(result["contrasts"]["V_exclusive"]["mean"], 0.2)
        self.assertEqual(result["verdicts"]["V_exclusive"], "meaningful gain")
        self.assertEqual(result["verdicts"]["V_progressive"], "equivalent within delta_J")
        self.assertAlmostEqual(result["contrasts"]["broadcast_cost_exclusive"]["mean"], 0.01 - 0.2)
        self.assertAlmostEqual(result["allowed_off"]["exclusive"]["mean"], 0.2)
        self.assertEqual(result["allowed_off"]["progressive"]["chosen"], "r1_silent")
        self.assertAlmostEqual(result["secondary_means"]["r0_silent"]["feedback_share"], 0.01)


if __name__ == "__main__":
    unittest.main()
