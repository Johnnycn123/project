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



class FamilyTests(unittest.TestCase):
    def test_keys_rank_by_their_best_alternative(self):
        rows = [{"key": "k1", "alternative": "fast", "D": 0.3}, {"key": "k1", "alternative": "progressive", "D": -0.1},
                {"key": "k2", "alternative": "fast", "D": -0.2}, {"key": "k2", "alternative": "fast", "D": 0.0},
                {"key": "k3", "alternative": "progressive", "D": 0.5}]
        ranked = s3.rank_cell("progressive-silent", "precise", rows)
        self.assertEqual([(r["key"], r["alternative"], r["n"]) for r in ranked],
                         [("k1", "progressive", 1), ("k2", "fast", 2), ("k3", "progressive", 1)])
        self.assertAlmostEqual(ranked[1]["mean_D"], -0.1)
        # A tie between alternatives goes to the action set's order.
        tie = s3.rank_cell("progressive-silent", "precise", [{"key": "k", "alternative": "progressive", "D": 0.0},
                                                             {"key": "k", "alternative": "fast", "D": 0.0}])
        self.assertEqual(tie[0]["alternative"], "fast")

    def test_every_cell_gets_the_same_number_of_candidates_with_its_anchors_first(self):
        ranking = [{"key": f"g0|smoothed_delay_us:0|last_delay_us:0|outstanding:0|since_ack_us:{i % 2}",
                    "alternative": "fast", "mean_D": -1.0 + i} for i in range(2)]
        sizes = set()
        for cell in s3.CELLS:
            entries = s3.family(cell, {"base": "precise", "ranking": ranking}, [1308, 2434])
            sizes.add(len(entries))
            anchors = [e["action"] for e in entries if e["kind"] == "anchor"]
            self.assertEqual(anchors, s3.ACTION_SETS[s3.cell_parts(cell)[0]])
            tables = [e for e in entries if e["kind"] == "table"]
            self.assertEqual([t["k"] for t in tables], list(range(1, len(tables) + 1)))
            # Beyond the ranked keys a larger k repeats the full table: same evaluations, lower index wins ties.
            self.assertEqual(tables[-1]["actions"], tables[1]["actions"])
            method = tables[0]["method"]
            self.assertEqual(method["policy"]["kind"], "action_table")
            self.assertEqual(method["thresholds_us"], [1308, 2434] if cell.endswith(("quantized", "free")) else [])
        self.assertEqual(sizes, {s3.BUDGET["candidates"]})

    def test_capability_reads_symbol_history_and_readiness_from_the_rule(self):
        key = "g1|smoothed_delay_us:1|last_delay_us:0|outstanding:0|since_ack_us:1"
        symbol = {"kind": "table", "base": "precise", "actions": [[f"{key}|symbol:2", "progressive"]]}
        found = s3.capability("progressive-quantized", symbol, 3)
        self.assertEqual((found["symbol"], found["history"], found["readiness"]), (True, True, True))
        self.assertEqual(found["example"], {"history": key, "actions_by_symbol": {0: "precise", 1: "precise",
                                                                                   2: "progressive"}})
        history = {"kind": "table", "base": "precise", "actions": [[key, "fast"]]}
        self.assertEqual(s3.capability("exclusive-silent", history, 3),
                         {"symbol": False, "history": True, "readiness": False, "example": None})
        anchor = {"kind": "anchor", "action": "progressive"}
        self.assertTrue(s3.capability("progressive-null", anchor, 3)["readiness"])
        self.assertEqual(s3.main_condition()["thresholds_us"], [1308, 2434])


if __name__ == "__main__":
    unittest.main()
