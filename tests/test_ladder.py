import struct
import unittest

from autonomy_lab import ladder as lad
from autonomy_lab import vision as v

BLURRED = v.Conditions(130.0, 0.6, 4.0, 2.0)
SHARP_NOISELESS = v.Conditions(200.0, 0.6, 0.5, 0.0)
LADDER = lad.Ladder(2, 4, 4, 2)


class LadderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.position, cls.prior = 7345.25, 7341.0
        cls.frame = v.render(cls.position, BLURRED, 20261209)

    def test_names_round_trip_and_settings_are_validated(self):
        self.assertEqual(LADDER.name, "c2s4-r4w2")
        self.assertEqual(lad.Ladder.from_name("c8s2-r8w4"), lad.Ladder(8, 2, 8, 4))
        self.assertEqual(lad.Ladder(4, 2, 2, 2).coarse_row_indices(), (30, 90, 150, 210))
        for bad in ("c2s4", "c2s4-r4", "x2s4-r4w2", "c02s4-r4w2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lad.Ladder.from_name(bad)
        for args in ((0, 4, 4, 2), (2, 0, 4, 2), (2, 4, 4, 0), (2, 100, 4, 2), (2.0, 4, 4, 2)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                lad.Ladder(*args)

    def test_the_coarse_stage_interpolates_between_its_samples(self):
        # On a noiseless image the legacy fast path resolves its four-pixel grid; the coarse stage of the same
        # rows and stride interpolates the crossing between the two samples that straddle it.
        for position in (8000.0, 8000.37, 8000.81, 8001.3):
            frame = v.render(position, v.Conditions(200.0, 0.6, 4.0, 0.0), 1)
            first, shared = lad.coarse(frame, LADDER, position + 1.0)
            with self.subTest(position=position):
                self.assertTrue(first.ok)
                # The ramp of a four-pixel blur is about as wide as the stride, so a straddling sample may sit
                # on a plateau: the interpolation keeps a small systematic error, far below the grid's.
                self.assertLess(abs(first.position_mm - position), 0.15)
                self.assertEqual(len(shared.crossings), first.edges)
        errors = [abs(v.fast(v.render(p, v.Conditions(200.0, 0.6, 4.0, 0.0), 1), p)[0].position_mm - p)
                  for p in (8000.0, 8000.37, 8000.81, 8001.3)]
        self.assertGreater(max(errors), 0.3)

    def test_the_refinement_reads_only_windows_around_the_coarse_crossings(self):
        first, shared = lad.coarse(self.frame, LADDER, self.prior)
        refined = lad.refine(self.frame, shared, LADDER, self.prior)
        self.assertTrue(first.ok and refined.ok)
        self.assertLess(abs(refined.position_mm - self.position), abs(first.position_mm - self.position))
        # Blank every pixel the refinement does not need: the windows' columns on its rows stay.
        columns = set()
        for x, _ in shared.crossings:
            column = int(x - 0.5)
            columns.update(range(max(column - LADDER.refine_half_window, 0),
                                 min(column + LADDER.refine_half_window + 1, v.WIDTH - 1) + 1))
        rows = tuple(tuple(level if (r % LADDER.refine_row_stride == 0 and c in columns) else 0
                           for c, level in enumerate(row)) for r, row in enumerate(self.frame.rows))
        blanked = v.Frame(self.frame.position_mm, self.frame.conditions, self.frame.seed, rows)
        self.assertEqual(lad.refine(blanked, shared, LADDER, self.prior), refined)
        # The direct precise path reads the whole image, so the same blanking ruins it.
        self.assertNotEqual(v.precise(blanked, self.prior), v.precise(self.frame, self.prior))

    def test_the_refinement_depends_on_the_shared_intermediate(self):
        _, shared = lad.coarse(self.frame, LADDER, self.prior)
        refined = lad.refine(self.frame, shared, LADDER, self.prior)
        self.assertEqual(lad.refine(self.frame, None, LADDER, self.prior),
                         v.Estimate("refine", None, 0, "no coarse result"))
        # Moving every coarse crossing by a full stripe half-period puts the windows on the wrong edges.
        moved = lad.Shared(shared.threshold, tuple((x + 32.0, falling) for x, falling in shared.crossings
                                                   if x + 32.0 < v.WIDTH - 4))
        self.assertNotEqual(lad.refine(self.frame, moved, LADDER, self.prior), refined)
        # Another threshold changes where the refinement places its crossings.
        shifted = lad.Shared(shared.threshold + 20.0, shared.crossings)
        self.assertNotEqual(lad.refine(self.frame, shifted, LADDER, self.prior).position_mm, refined.position_mm)

    def test_failures_are_declared_not_guessed(self):
        flat = v.render(1000.0, v.Conditions(10.0, 0.6, 4.0, 0.0), 3)
        first, shared = lad.coarse(flat, LADDER, 1000.0)
        self.assertEqual((first.ok, first.reason, shared), (False, "contrast", None))
        self.assertFalse(lad.refine(flat, shared, LADDER, 1000.0).ok)
        results = lad.estimate_all(flat, LADDER, 1000.0)
        self.assertEqual((results["fast"], results["refine"]), (None, None))
        self.assertIsNotNone(results["precise"])

    def test_the_uniform_codec_sends_every_path_in_one_13_byte_layout(self):
        codec = lad.UniformCodec()
        estimate = v.Estimate("fast", 1234.567, 4)
        for path in v.PATHS:
            message = codec.encode(path, 9, 4321, estimate, 7)
            with self.subTest(path=path):
                self.assertEqual(len(message), 13)
                self.assertEqual(codec.message_bytes(path), 13)
                decoded = codec.decode(message)
                self.assertEqual(decoded[:3], (path, 9, 4321))
                self.assertEqual(decoded[4], 7)
                self.assertLessEqual(abs(decoded[3] - 1234.567), 1 / 512)
        self.assertEqual(codec.encode("fast", 1, 2, v.Estimate("fast", 0.5, 1)),
                         struct.pack("<IIiB", 1, 2, 128, 1))
        self.assertAlmostEqual(codec.quantization_variance("refine"), 1 / (256 ** 2 * 12))
        with self.assertRaises(ValueError):
            codec.encode("fast", 1, 2, v.Estimate("fast", None, 0))
        with self.assertRaises(ValueError):
            codec.decode(b"\x00" * 11)

    def test_the_legacy_codec_is_study001s(self):
        codec = lad.LegacyCodec()
        estimate = v.Estimate("fast", 1234.567, 4)
        for path in v.PATHS:
            self.assertEqual(codec.encode(path, 3, 5, estimate, 2), v.encode(path, 3, 5, estimate, 2))
            self.assertEqual(codec.message_bytes(path), v.message_bytes(path))
        self.assertEqual(codec.message_bytes("fast"), 11)
        self.assertAlmostEqual(codec.quantization_variance("fast"), 4 / 12)
        # The legacy coarse message rounds to 2 mm; the uniform one to 1/256 mm.
        self.assertAlmostEqual(lad.transmitted_error(codec, "fast", estimate, 1234.567), 1234.0 - 1234.567)
        self.assertLessEqual(abs(lad.transmitted_error(lad.UniformCodec(), "fast", estimate, 1234.567)), 1 / 512)
        self.assertIsNone(lad.transmitted_error(codec, "fast", v.Estimate("fast", None, 0), 0.0))


if __name__ == "__main__":
    unittest.main()
