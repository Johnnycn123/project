"""Version-independent float sums and the cross-environment criterion for derived floats."""

import hashlib
import struct
import unittest

from autonomy_lab import vision
from autonomy_lab.numeric import REPRODUCTION_RTOL, ordered_sum, reproduces

# SHA-256 of the noise table as Python 3.10 built it for every frozen record (little-endian doubles).
# Python 3.12's compensated builtin sum gives 08b03f19..., with 1897 of the 4096 values changed in their
# last bits; ordered_sum restores the recorded table on every version.
NOISE_TABLE_SHA256 = "0ae0201ca4be48c4568758ab21c85114b887857f992b778d97badad859bf81cf"


class OrderedSumTests(unittest.TestCase):
    def test_floats_are_added_left_to_right_with_one_rounding_each(self):
        # Compensated summation keeps the 1.0 that sequential addition loses at 1e16.
        self.assertEqual(ordered_sum([1e16, 1.0, -1e16]), 0.0)
        self.assertEqual(ordered_sum([0.1] * 10), ((((((((0.1 + 0.1) + 0.1) + 0.1) + 0.1) + 0.1) + 0.1) + 0.1)
                                                   + 0.1) + 0.1)
        self.assertEqual(ordered_sum(x for x in (0.5, 0.25)), 0.75)

    def test_integers_stay_exact_and_empty_sums_are_the_start(self):
        self.assertEqual(ordered_sum([2 ** 60, 1, -(2 ** 60)]), 1)
        self.assertIs(type(ordered_sum([True, True])), int)
        self.assertEqual(ordered_sum([]), 0)
        self.assertEqual(ordered_sum([], 2.5), 2.5)

    def test_the_noise_table_is_the_recorded_one(self):
        packed = struct.pack(f"<{len(vision.NOISE)}d", *vision.NOISE)
        self.assertEqual(hashlib.sha256(packed).hexdigest(), NOISE_TABLE_SHA256)


class ReproductionTests(unittest.TestCase):
    def test_equal_values_and_rounding_level_differences_reproduce(self):
        self.assertTrue(reproduces(1.123647857804614, 1.123647857804614))
        # Python 3.12's change before ordered_sum: 1.1236478578046079 against the recorded 1.123647857804614.
        self.assertTrue(reproduces(1.1236478578046079, 1.123647857804614))
        self.assertTrue(reproduces(0.0, 5e-10))

    def test_a_substantive_change_does_not_reproduce(self):
        # The fast and precise branches of the reviewed decision differ by 4.7e-4 in J.
        self.assertFalse(reproduces(1.123647857804614, 1.1231810562228648))
        self.assertFalse(reproduces(2.0, 2.0 * (1 + 10 * REPRODUCTION_RTOL)))

    def test_a_difference_of_costs_is_judged_against_the_costs(self):
        # D = 13.51 as the difference of two window costs summing to 80: rounding scales with the costs.
        self.assertTrue(reproduces(13.510148 + 3e-8, 13.510148, scale=80.0))
        self.assertFalse(reproduces(13.510148 + 3e-8, 13.510148))
        self.assertFalse(reproduces(13.510148 + 1e-6, 13.510148, scale=80.0))
        # A near-zero difference of large costs is still judged against the costs.
        self.assertTrue(reproduces(1e-8, 0.0, scale=40.0))
        self.assertFalse(reproduces(1e-7, 0.0, scale=40.0))


if __name__ == "__main__":
    unittest.main()
