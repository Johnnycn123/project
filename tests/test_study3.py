"""STUDY-003's stage logic: the main-condition rule and the opportunity statistics."""

import json
import unittest
from pathlib import Path

from autonomy_lab import ladder_profile as lp
from autonomy_lab import study3 as s3

ROOT = Path(__file__).resolve().parents[1]
RULE = {"in_time_band": [0.25, 0.75], "tie": 0.025}


def entry(load, scale, q):
    return {"load": load, "cpu_scale": scale, "in_time_share": q}


class MainConditionTests(unittest.TestCase):
    def test_overlap_closest_to_one_half_with_ties_by_scale_then_load(self):
        stats = {"a": entry(0.35, 4.0, 0.52), "b": entry(0.10, 2.0, 0.54), "c": entry(0.65, 2.0, 0.40),
                 "d": entry(0.35, 1.0, 0.95), "e": entry(0.35, 8.0, 0.20)}
        outcome = s3.choose_condition(stats, RULE, low_increment=True)
        self.assertEqual(outcome["status"], "covered")
        self.assertEqual(outcome["overlapping"], ["b", "c", "a"])
        # a (0.02 from one half) and b (0.04) are tied within 0.025; b has the smaller processor scale.
        self.assertEqual((outcome["tied"], outcome["main"]), (["b", "a"], "b"))

    def test_without_low_increment_or_overlap_the_nearest_reachable_point(self):
        stats = {"a": entry(0.35, 1.0, 0.95), "b": entry(0.10, 1.0, 0.97), "c": entry(0.65, 2.0, 0.80)}
        outcome = s3.choose_condition(stats, RULE, low_increment=True)
        self.assertEqual((outcome["status"], outcome["main"]), ("not covered", "c"))
        self.assertIn("unverified", outcome["h3_antecedent"])
        covered = s3.choose_condition({"a": entry(0.35, 4.0, 0.5)}, RULE, low_increment=False)
        self.assertEqual(covered["status"], "not covered")

    def test_statistics_count_refinements_on_the_air_without_reading_cost(self):
        profile = lp.LadderProfile(json.loads((ROOT / "studies" / "study_003" / "sensing" / "profile.json").read_text(
            encoding="utf-8")))
        run = {"diagnostics": {"counts": {"frames|progressive": 10, "frames|skipped": 2,
                                          "progressive|refined_sent": 6, "progressive|coarse_sent_refine_later": 3,
                                          "progressive|coarse_sent_no_refine": 1},
                               "cpu": {"busy_us|progressive|refine": 1000, "refine_off_air_us": 400},
                               "raw": {"waits_us": {"progressive": [248, 300, 1000, 2000]}, "refine_us": [150] * 10}}}
        stats = s3.opportunity_statistics([run, run], profile, 2.0)
        self.assertEqual((stats["refined_on_air"], stats["coarse_on_air"]), (12, 8))
        self.assertAlmostEqual(stats["in_time_share"], 0.6)
        self.assertEqual(stats["wait_us"]["p50"], 1000)
        coarse, precise = stats["median_service_us"]["coarse"], stats["median_service_us"]["precise"]
        self.assertAlmostEqual(stats["h2_ratio"], 1000 / (precise - coarse))
        self.assertNotIn("cost", json.dumps(stats))


if __name__ == "__main__":
    unittest.main()
