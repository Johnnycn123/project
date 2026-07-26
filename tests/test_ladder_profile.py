import copy
import json
import math
import unittest

from autonomy_lab import calibration as c
from autonomy_lab import ladder as lad
from autonomy_lab import ladder_profile as lp
from autonomy_lab import vision as v

BINS = (("normal-blurred-clean", v.Conditions(130.0, 0.6, 4.0, 2.0)),
        ("dim-blurred-noisy", v.Conditions(25.0, 0.6, 4.0, 8.0)))
PLAN = {
    "kind": lp.PLAN_KIND, "schema_version": lp.SCHEMA, "namespace": "test/ladder-measure",
    "grid": {"coarse_rows": [2], "coarse_stride": [4, 8], "refine_row_stride": [8], "refine_half_window": [2]},
    "rounds": 2, "batch_per_bin": 1, "weights": {"normal-blurred-clean": 0.4, "dim-blurred-noisy": 0.25},
    "selection": {"max_coarse_failure": 0.02, "max_refine_failure_excess": 0.01, "refine_rms_ratio": 2.0,
                  "refine_rms_slack_mm": 0.01, "low_increment_fraction": 1 / 3, "coarse_time_fraction": 0.25,
                  "pareto_keys": ["coarse_rms_mm", "coarse_p50_us", "refine_increment_p50_us", "refine_rms_mm"],
                  "coarse_time_cap_vs_legacy": 2.0, "tie_fraction": 0.05},
}


class MeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.anchor = c.campaign(2, "test/ladder-anchor", BINS)
        cls.measurement = lp.measure(copy.deepcopy(PLAN), cls.anchor)

    def test_every_frame_is_timed_in_every_round_for_every_job(self):
        m = self.measurement
        self.assertTrue(m["checks"]["anchor_errors_reproduced"])
        self.assertTrue(m["checks"]["errors_repeat_every_round"])
        self.assertEqual(m["jobs"], ["precise", "legacy", "c2s4-r8w2", "c2s8-r8w2"])
        self.assertEqual(len(m["records"]), 4)
        self.assertEqual(len(m["rounds_log"]), 2 * 2)
        for record in m["records"]:
            self.assertEqual(len(record["ns"]["precise"]), 2)
            for job in m["jobs"][1:]:
                for first, second in record["ns"][job]:
                    self.assertGreater(first, 0)
                    self.assertGreater(second, 0)
            ok, edges, reason, error, sent = record["results"]["c2s4-r8w2"]["refine"]
            if ok:
                self.assertLessEqual(abs(sent - error), 1 / 512 + 1e-12)
            legacy = record["results"]["legacy"]["coarse"]
            if legacy[0]:
                # The anchor's coarse message rounds to 2 mm; under the uniform codec only to 1/256 mm.
                self.assertLessEqual(abs(legacy[4] - legacy[3]), 1.0 + 1e-9)
                uniform = record["results"]["legacy"]["coarse_uniform"]
                self.assertLessEqual(abs(uniform[4] - uniform[3]), 1 / 512 + 1e-12)
        self.assertIn("ac_line", m["environment"])

    def test_a_frame_that_is_not_the_anchors_voids_the_measurement(self):
        anchor = copy.deepcopy(self.anchor)
        record = next(r for r in anchor["records"] if r["precise"]["ok"])
        record["precise"]["error_mm"] += 1e-12
        tampered = lp.measure(copy.deepcopy(PLAN), anchor)
        self.assertFalse(tampered["checks"]["anchor_errors_reproduced"])
        self.assertEqual(tampered["checks"]["anchor_mismatches"], [record["frame"]])

    def test_summaries_weight_the_closed_loop_bins_and_keep_tails(self):
        summary = lp.summarize(self.measurement)
        entry = summary["candidates"]["c2s4-r8w2"]
        for stage in ("coarse", "refine"):
            weighted = entry[stage]["weighted"]
            self.assertTrue(0 <= weighted["failure_share"] <= 1)
            self.assertLessEqual(weighted["time_us"]["p50"], weighted["time_us"]["p99"])
            for name, item in entry[stage]["bins"].items():
                self.assertEqual(item["frames"], 2)
                self.assertLessEqual(item["time_us"]["min"], item["time_us"]["max"])
        self.assertLessEqual(entry["chain_us"]["p50"], entry["chain_us"]["p99"])
        self.assertEqual(set(summary["repeatability"]), {"precise/precise", "legacy/coarse", "legacy/refine",
                                                         "c2s4-r8w2/coarse", "c2s4-r8w2/refine", "c2s8-r8w2/coarse",
                                                         "c2s8-r8w2/refine"})

    def test_the_profile_replays_errors_and_times_of_one_frame_and_round(self):
        document = lp.profile_document(self.measurement, "x" * 64, "c2s4-r8w2")
        self.assertEqual(len(document["records"]), 4 * 2)
        profile = lp.LadderProfile(json.loads(json.dumps(document)))
        self.assertEqual(profile.ladder, lad.Ladder(2, 4, 8, 2))
        rows = [r for r in document["records"] if r["bin"] == "normal-blurred-clean"]
        service = profile.draw("normal-blurred-clean", 0.6)
        row = rows[int(0.6 * len(rows))]
        self.assertEqual(service.service_us, {p: max(1, math.ceil(row[p]["ns"] / 1000)) for p in v.PATHS})
        self.assertEqual(service.error_mm, {p: row[p]["error_mm"] for p in v.PATHS})
        self.assertEqual(service.payload_bytes, {p: 13 for p in v.PATHS})
        record = next(r for r in self.measurement["records"] if r["frame"] == row["frame"])
        self.assertEqual(row["fast"]["error_mm"], record["results"]["c2s4-r8w2"]["coarse"][3])
        self.assertEqual(row["fast"]["ns"], record["ns"]["c2s4-r8w2"][row["round"]][0])
        self.assertEqual(row["refine"]["ns"], record["ns"]["c2s4-r8w2"][row["round"]][1])
        self.assertEqual(row["precise"]["ns"], record["ns"]["precise"][row["round"]])
        errors = {r["frame"]: r["refine"]["error_mm"] for r in rows if r["refine"]["ok"] and not r["refine"]["gross"]}
        expected = sum(e * e for e in errors.values()) / len(errors) + lad.UniformCodec().quantization_variance("refine")
        self.assertAlmostEqual(profile.error_variance("refine", "normal-blurred-clean"), max(expected, 1e-4))
        self.assertEqual(profile.bin_for(v.Conditions(120.0, 0.6, 2.5, 2.0)), "normal-blurred-clean")
        self.assertEqual(profile.bin_name(profile.bin_index("dim-blurred-noisy")), "dim-blurred-noisy")
        self.assertEqual(set(profile.estimate_frame(v.render(9000.0, BINS[0][1], 5), 9001.0)), set(v.PATHS))
        with self.assertRaises(ValueError):
            lp.profile_document(self.measurement, "x" * 64, "legacy")


def fake_summary(candidates: dict, precise=(0.0, 0.01, 800.0), legacy_p50=30.0) -> dict:
    """A summary with given weighted metrics: coarse (failure, rms, p50), refine (failure, rms, p50), chain p50."""
    def stage(failure, rms, p50):
        return {"weighted": {"failure_share": failure, "sent_rms_mm": rms, "algorithm_rms_mm": rms,
                             "sent_mean_mm": 0.0, "time_us": {"p50": p50, "p90": p50, "p99": p50}}, "bins": {}}
    return {"precise": stage(*precise), "legacy": {"coarse": stage(0.0, 0.6, legacy_p50)},
            "candidates": {name: {"coarse": stage(*m[0]), "refine": stage(*m[1]), "chain_us": {"p50": m[2]}}
                           for name, m in candidates.items()}}


class SelectionRuleTests(unittest.TestCase):
    def test_feasibility_front_cap_and_ties(self):
        summary = fake_summary({
            "a": ((0.0, 0.10, 50.0), (0.0, 0.010, 100.0), 150.0),
            "b": ((0.0, 0.104, 40.0), (0.0, 0.012, 90.0), 130.0),   # tied with a on coarse RMS, faster chain
            "c": ((0.0, 0.05, 200.0), (0.0, 0.010, 100.0), 300.0),  # better coarse, above the 60 us cap
            "d": ((0.05, 0.01, 20.0), (0.0, 0.010, 50.0), 70.0),    # too many coarse failures
            "e": ((0.0, 0.10, 50.0), (0.0, 0.010, 300.0), 350.0),   # increment above a third of precise
            "f": ((0.0, 0.20, 55.0), (0.0, 0.012, 100.0), 155.0),   # dominated by a
        })
        outcome = lp.select(summary, PLAN)
        self.assertEqual(sorted(outcome["feasible"]), ["a", "b", "c", "f"])
        self.assertFalse(outcome["candidates"]["d"]["checks"]["coarse_failure"])
        self.assertFalse(outcome["candidates"]["e"]["checks"]["low_increment"])
        self.assertEqual(outcome["front"], ["a", "b", "c"])
        self.assertEqual(outcome["coarse_time_cap_us"], 60.0)
        self.assertEqual(outcome["eligible"], ["a", "b"])
        self.assertEqual((outcome["status"], outcome["tied"], outcome["working_point"]), ("selected", ["b", "a"], "b"))

    def test_without_a_candidate_under_the_cap_the_fastest_front_coarse_stage(self):
        summary = fake_summary({"c": ((0.0, 0.05, 200.0), (0.0, 0.010, 100.0), 300.0),
                                "g": ((0.0, 0.08, 150.0), (0.0, 0.010, 100.0), 250.0)})
        outcome = lp.select(summary, PLAN)
        self.assertEqual((outcome["status"], outcome["working_point"]), ("no candidate within the coarse time cap", "g"))

    def test_with_no_feasible_candidate_the_nearest_reachable_point(self):
        summary = fake_summary({"x": ((0.10, 0.05, 50.0), (0.0, 0.010, 100.0), 150.0),
                                "y": ((0.03, 0.05, 50.0), (0.0, 0.010, 400.0), 450.0)})
        outcome = lp.select(summary, PLAN)
        self.assertEqual(outcome["status"], "not covered")
        # x violates the failure share by 0.08; y by 0.01 plus an increment 50% above 266.7 us.
        self.assertEqual(outcome["working_point"], "x")


if __name__ == "__main__":
    unittest.main()
