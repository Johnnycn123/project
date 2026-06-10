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


class ArtefactTests(unittest.TestCase):
    def results(self):
        records = []
        for episode in range(4):
            for arm in study.ARMS:
                records.append({"condition": "bursty", "episode": episode, "arm": arm, "cost": 1.0 + 0.01 * episode,
                                "metrics": {"rms_position_mm": 1.0, "rms_speed_mm_s": 1.0, "rms_control_mm_s2": 1.0,
                                            "mean_age_us": 1.0, "worst_group_cost": 1.0, "group_failures": 0},
                                "counts": {k: 0 for k in ("missed_ticks", "refine_dropped", "superseded",
                                                          "skipped_cpu", "precise", "progressive", "fast")},
                                "ledger": {"feedback": 0, "window_us": [0, 1000]}})
        protocol = {"metric": {"delta_J": 0.05},
                    "primary": {"allowed_off": {"bursty": {"exclusive": "r0_silent", "progressive": "r1_silent"}}}}
        return study.analyze(records, protocol)

    def test_figures_are_well_formed_svg_with_a_hover_title_per_mark(self):
        import xml.etree.ElementTree as ElementTree
        from autonomy_lab import svgplot

        for figure, marks in ((study.contrast_figure(self.results()), len(study.CONTRAST_ROWS)),
                              (study.cost_figure(self.results()), 4)):
            root = ElementTree.fromstring(figure)
            self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
            titles = root.findall(".//{http://www.w3.org/2000/svg}title")
            self.assertGreaterEqual(len(titles), marks + 1)
        self.assertEqual(svgplot.nice_ticks(-0.05, 0.05, 4), [-0.05, -0.025, 0.0, 0.025, 0.05])
        self.assertEqual(svgplot.nice_ticks(0, 9, 3), [0, 5])

    def test_the_trace_window_follows_the_frame_delivered_latest_in_the_second_arm(self):
        def trace(delays):
            rows = [{"group": 0, "frame": k, "sample_us": 10_000 * k + 1_000, "action": "precise",
                     "published": [(10_000 * k + 2_000, "precise")],
                     "delivered": [10_000 * k + 3_000 + delays.get(k, 0), "precise"]} for k in range(5)]
            rows += [{"group": 0, "tick": k, "t_us": 10_000 * k, "e_p": 0.1 * k} for k in range(8)]
            frames = [{"id": f"t{k}.data", "kind": "data", "source": "leader0", "receivers": ["follower0"],
                       "start_us": 10_000 * k + 2_500 + delays.get(k, 0), "end_us": 10_000 * k + 3_000 + delays.get(k, 0),
                       "delivered_us": 10_000 * k + 3_000, "wire_symbol": None, "path": "precise"} for k in range(5)]
            return {"rows": rows, "frames": frames, "transactions": []}

        traces = {"r0_silent": {"cost": 1.0, "trace": trace({})},
                  "r0_filler": {"cost": 1.1, "trace": trace({2: 700, 3: 200})}}
        extract = study.trace_window(traces)
        self.assertEqual((extract["frame"], extract["delivery_gap_us"]), (2, 700))
        self.assertEqual(extract["window_us"], [21_000 - 5_000, 23_700 + 20_000])
        for arm in traces:
            self.assertEqual([r["frame"] for r in extract["arms"][arm]["sensing_frames"]], [2, 3, 4])
        self.assertIn("<svg", study.trace_figure({"condition": "bursty", "episode": 0, **extract}, "trace"))


class ProtocolDocumentTests(unittest.TestCase):
    def test_the_protocol_document_renders_every_arm_condition_and_input(self):
        arms = {c: {arm: study.candidates(arm)[0].describe() for arm in study.ARMS} for c in study.CONDITIONS}
        protocol = {
            "frozen_at_utc": "2026-12-07T00:00:00Z", "conditions": study.CONDITIONS, "arms": arms,
            "base_config": __import__("dataclasses").asdict(study.BASE),
            "primary": {"allowed_off": {c: {"exclusive": "r0_silent", "progressive": "r1_silent"}
                                        for c in study.CONDITIONS}},
            "metric": {"tol_position_mm": 10.0, "tol_speed_mm_s": 20.0, "control_ref_mm_s2": 500.0,
                       "warmup_ticks": 50, "delta_J": 0.05, "delta_J_basis": "basis."},
            "interval": "t", "episodes_per_condition": 30, "episodes_basis": "pilot.",
            "failures": {"group_failure": "a", "episode_failure": "b", "timeout": "c"},
            "namespaces": {"tuning": "t", "pilot": "p", "heldout": "h"}, "seed_derivation": "sha",
            "inputs": {"profile_version": "v", "profile_sha256": "x", "tuning_sha256": "y", "pilot_sha256": "z"},
            "resources": {"workers": 8, "memory_limit_mb": 4096, "pilot_per_episode_arm_wall_s": 1.0,
                          "pilot_peak_worker_memory_mb": 90.0},
            "fidelity": {"batch": "replay", "validation": "image"},
        }
        text = study.protocol_markdown(protocol, "studies/study_001/protocol.json")
        for condition in study.CONDITIONS:
            # One row per arm, plus the allowed-off choice row.
            self.assertEqual(text.count(f"| {condition} | r"), len(study.ARMS) + 1)
        self.assertIn("always precise; dark images always precise", text)
        self.assertIn("follow the recommendation; always precise", text)
        self.assertIn("30 个独立留出回合", text)
