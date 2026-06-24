import hashlib
import random
import unittest

from autonomy_lab import vision as v


NORMAL = v.Conditions(130.0, 0.6, 2.0, 4.0)


def digest(frame):
    return hashlib.sha256(bytes(level for row in frame.rows for level in row)).hexdigest()


class RenderingTests(unittest.TestCase):
    def test_a_frame_is_rebuilt_bit_for_bit_from_position_conditions_and_seed(self):
        frame = v.render(1234.5, NORMAL, 20261206)
        # Pinned across platforms and Python versions: only exact arithmetic and random.random.
        self.assertEqual(digest(frame), "a9c96ee4832a3d9d7ad76b02d32214316817cdbb1a7b28b594c7a248070c3ec6")
        self.assertEqual(frame, v.render(1234.5, NORMAL, 20261206))
        self.assertNotEqual(frame.rows, v.render(1234.5, NORMAL, 20261207).rows)
        self.assertEqual((len(frame.rows), len(frame.rows[0])), (v.HEIGHT, v.WIDTH))

    def test_the_noiseless_profile_integrates_stripes_exactly(self):
        sharp = v.Conditions(200.0, 0.5, 0.0, 0.0)
        # Position 80 puts the image's left edge at floor 0: dark for 16 mm, then light.
        levels = v.profile(80.0, sharp)
        self.assertEqual(levels[:32], [100.0] * 32)
        self.assertEqual(levels[32:64], [200.0] * 32)
        half = v.profile(80.25, sharp)
        self.assertEqual(half[31], 150.0)
        # A two-pixel blur widens column 31 to [15, 16.5) mm, two thirds of it dark.
        blurred = v.profile(80.0, v.Conditions(200.0, 0.5, 2.0, 0.0))
        self.assertAlmostEqual(blurred[31], 200.0 - 100.0 * 2 / 3)
        self.assertLess(abs(sum(v.NOISE) / len(v.NOISE)), 0.05)
        self.assertLess(abs(sum(x * x for x in v.NOISE) / len(v.NOISE) - 1), 0.05)

    def test_conditions_are_validated(self):
        for bad in ((0, 0.6, 1, 1), (300, 0.6, 1, 1), (100, 0, 1, 1), (100, 1.5, 1, 1), (100, 0.6, -1, 1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                v.Conditions(*bad)


class EstimatorTests(unittest.TestCase):
    def test_paths_on_clean_frames_resolve_as_designed(self):
        rng = random.Random(7)
        errors = {path: [] for path in v.PATHS}
        for index in range(12):
            truth = rng.uniform(0, 20000)
            prior = truth + rng.uniform(-6, 6)
            frame = v.render(truth, NORMAL, index)
            fast, coarse = v.fast(frame, prior)
            for estimate in (fast, v.refine(frame, coarse, prior), v.precise(frame, prior)):
                errors[estimate.path].append(abs(estimate.position_mm - truth))
        # Fast places crossings between samples four pixels apart: within about a millimetre.
        self.assertLess(max(errors["fast"]), 1.5)
        self.assertGreater(max(errors["fast"]), 0.2)
        self.assertLess(max(errors["precise"]), 0.1)
        self.assertLess(max(errors["refine"]), 0.1)

    def test_phase_unwraps_around_the_prior_within_a_quarter_period(self):
        frame = v.render(5000.0, NORMAL, 3)
        for prior in (4992.5, 5000.0, 5007.5):
            with self.subTest(prior=prior):
                self.assertLess(abs(v.precise(frame, prior).position_mm - 5000.0), 0.1)
        self.assertGreater(abs(v.precise(frame, 5020.0).position_mm - 5000.0), 30)

    def test_failures_are_declared_not_guessed(self):
        blank = v.render(100.0, v.Conditions(3.0, 0.6, 1.0, 0.0), 1)
        fast, coarse = v.fast(blank, 100.0)
        self.assertEqual((fast.ok, fast.reason, coarse), (False, "contrast", None))
        self.assertEqual(v.precise(blank, 100.0).reason, "contrast")
        self.assertEqual(v.refine(blank, None, 100.0).reason, "no coarse result")
        dark = v.render(100.0, v.Conditions(10.0, 0.6, 0.5, 2.0), 11)
        self.assertTrue(v.precise(dark, 100.0).ok)

    def test_messages_carry_the_measured_sizes_and_round_trip(self):
        frame = v.render(1234.5, NORMAL, 20261206)
        fast, coarse = v.fast(frame, 1236.0)
        refined = v.refine(frame, coarse, 1236.0)
        coarse_message = v.encode("fast", 41, 12_000, fast)
        fine_message = v.encode("refine", 41, 12_000, refined, quality=13)
        self.assertEqual((len(coarse_message), len(fine_message)), (11, 13))
        self.assertEqual((v.message_bytes("fast"), v.message_bytes("precise")), (11, 13))
        self.assertEqual(v.decode(coarse_message)[:3], ("fast", 41, 12_000))
        self.assertEqual(v.decode(coarse_message)[3:], (1234.0, 0))
        path, frame_id, sample_us, position, quality = v.decode(fine_message)
        self.assertEqual((path, frame_id, sample_us, quality), ("refine", 41, 12_000, 13))
        with self.assertRaises(ValueError):
            v.encode("fast", 1, 1, fast, quality=64)
        self.assertLess(abs(position - refined.position_mm), 1 / 32)
        with self.assertRaises(ValueError):
            v.encode("fast", 1, 1, v.Estimate("fast", None, 0, "contrast"))
        with self.assertRaises(ValueError):
            v.decode(b"\x00" * 12)


if __name__ == "__main__":
    unittest.main()
