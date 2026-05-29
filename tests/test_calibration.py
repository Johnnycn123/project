import json
import math
import unittest

from autonomy_lab import calibration as c
from autonomy_lab import vision as v


BINS = (("normal", v.Conditions(130.0, 0.6, 1.0, 2.0)), ("dark", v.Conditions(10.0, 0.6, 4.0, 8.0)))


class CampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = c.campaign(3, "test/campaign", BINS)
        cls.second = c.campaign(3, "test/campaign", BINS)

    def test_records_pair_all_paths_on_one_frame_with_errors_times_and_sizes(self):
        self.assertEqual([r["bin"] for r in self.first["records"]], ["normal"] * 3 + ["dark"] * 3)
        for record in self.first["records"]:
            self.assertEqual(set(record) >= {"frame", "bin", "seed", "position_mm", "prior_mm", "order"}, True)
            for path in v.PATHS:
                entry = record[path]
                self.assertGreater(entry["ns"], 0)
                if entry["ok"]:
                    self.assertEqual(entry["bytes"], v.message_bytes(path))
                    self.assertEqual(entry["gross"], abs(entry["error_mm"]) > v.GROSS_ERROR_MM)
                else:
                    self.assertEqual((entry["error_mm"], entry["bytes"], entry["gross"]), (None, None, True))
            if not record["fast"]["ok"]:
                self.assertFalse(record["refine"]["ok"])
        self.assertEqual(set(self.first["environment"]) >= {"python", "platform", "logical_cpus"}, True)
        self.assertRegex(self.first["version"], r"^[0-9a-f]{16}$")

    def test_a_remeasurement_replays_the_frames_and_compares_times_as_distributions(self):
        result = c.compare(self.first, self.second)
        self.assertTrue(result["same_frames"])
        for path, entry in result["paths"].items():
            with self.subTest(path=path):
                self.assertTrue(entry["errors_identical"])
                self.assertGreater(entry["median_ratio"], 0)
                self.assertTrue(0 <= entry["ks_distance"] <= 1)
        other = c.campaign(3, "test/other", BINS)
        self.assertFalse(c.compare(self.first, other)["same_frames"])

    def test_namespaces_isolate_the_frames_they_generate(self):
        seeds = {r["seed"] for r in self.first["records"]}
        held_out = {c.derive_seed("heldout/sensing", "image", i) for i in range(6)}
        self.assertFalse(seeds & held_out)
        self.assertEqual(c.derive_seed("a", 1), c.derive_seed("a", 1))
        self.assertNotEqual(c.derive_seed("a", 1), c.derive_seed("a", 2))

    def test_the_service_profile_replays_one_paired_record_per_draw(self):
        profile = c.ServiceProfile(json.loads(json.dumps(self.first)))
        self.assertEqual(profile.version, self.first["version"])
        self.assertEqual(profile.bin_for(v.Conditions(120.0, 0.6, 1.5, 3.0)), "normal")
        self.assertEqual(profile.bin_for(v.Conditions(12.0, 0.6, 3.0, 6.0)), "dark")
        service = profile.draw("normal", 0.5)
        record = [r for r in self.first["records"] if r["bin"] == "normal"][1]
        self.assertEqual(service.record, record["frame"])
        for path in v.PATHS:
            self.assertEqual(service.service_us[path], max(1, math.ceil(record[path]["ns"] / 1000)))
            self.assertEqual(service.error_mm[path], record[path]["error_mm"])
            self.assertEqual(service.ok[path], record[path]["ok"])
        self.assertEqual(profile.draw("normal", 0.5), service)
        self.assertEqual(profile.draw("normal", 0.999).record, [r for r in self.first["records"]
                                                               if r["bin"] == "normal"][2]["frame"])
        with self.assertRaises(ValueError):
            c.ServiceProfile({"kind": "other"})
        good = [r["precise"]["error_mm"] for r in self.first["records"] if not r["precise"]["gross"]]
        self.assertAlmostEqual(profile.error_variance("precise"), sum(e * e for e in good) / len(good))
        self.assertEqual(profile.median_service_us("fast"), sorted(
            max(1, math.ceil(r["fast"]["ns"] / 1000)) for r in self.first["records"])[3])


class DistributionTests(unittest.TestCase):
    def test_ks_distance_and_quantiles(self):
        self.assertEqual(c.ks_statistic([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertEqual(c.ks_statistic([1, 2, 3], [4, 5, 6]), 1.0)
        self.assertAlmostEqual(c.ks_statistic([1, 2, 3, 4], [3, 4, 5, 6]), 0.5)
        self.assertEqual(c.quantiles(list(range(10))), [1, 5, 9])


class SendBufferTests(unittest.TestCase):
    def test_replacement_is_accepted_only_before_the_sender_takes_the_slot(self):
        buffer = c.SendBuffer()
        buffer.put(1, b"coarse")
        self.assertTrue(buffer.replace(1, b"fine"))
        self.assertFalse(buffer.replace(2, b"other frame"))
        self.assertEqual(buffer.take(), (1, b"fine"))
        self.assertFalse(buffer.replace(1, b"too late"))
        self.assertIsNone(buffer.take())
        with self.assertRaises(ValueError):
            buffer.put(1, b"again")
        buffer.put(2, b"next")
        with self.assertRaises(ValueError):
            buffer.put(3, b"while full")

    def test_threaded_races_send_each_frame_once_with_the_content_the_boundary_allows(self):
        outcome = c.send_buffer_trials(12, "test/send-buffer")
        self.assertEqual((outcome["trials"], outcome["violations"]), (12, 0))
        self.assertEqual(outcome["replaced_before_send"] + outcome["kept_coarse_after_send"], 12)


if __name__ == "__main__":
    unittest.main()
