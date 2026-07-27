"""The family bounds: the sandwich E L <= V* <= E U, its parts, its worked examples and its inference."""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from autonomy_lab import family_bounds as fb


def brute_force(p, silent, paid) -> Fraction:
    """V* by listing every fixed rule's expected cost, written apart from ``exact``."""
    best = lambda table: min(sum(pi * Fraction(c) for pi, c in zip(p, costs)) for costs in table.values())
    return best(silent) - best(paid)


class ExactTests(unittest.TestCase):
    def test_the_worked_examples(self):
        examples = fb.worked_examples()
        tight = examples["tight"]["values"]
        self.assertEqual((tight["E L"], tight["V*"], tight["E U"]), (-1, -1, -1))
        noise = examples["ranking_noise"]["values"]
        self.assertEqual((noise["E L"], noise["V*"], noise["E U"]), (-1, 0, 0))
        self.assertEqual(noise["gap_A"], 1)
        selection = examples["selection_error"]["values"]
        self.assertEqual((selection["E L"], selection["V*"], selection["E U"]), (-1, -1, 0))
        self.assertEqual(selection["selection_A"], 1)
        fallacy = examples["fallacy"]["values"]
        self.assertEqual(fallacy["V*"], 0)
        self.assertEqual(fallacy["per_episode_minimum"], 1)        # a spurious paid advantage of 20 delta_J

    def test_independent_enumeration_on_random_finite_instances(self):
        tight_lower = tight_upper = 0
        for seed in range(400):
            case = fb.random_instance(seed)
            values = fb.exact(case["p"], case["A"], case["B"], case["a0"], case["b0"])
            v_star = brute_force(case["p"], case["A"], case["B"])
            self.assertEqual(values["V*"], v_star)
            self.assertLessEqual(values["E L"], v_star)
            self.assertLessEqual(v_star, values["E U"])
            # The two gaps are exactly a ranking-noise gap plus a selection error.
            self.assertEqual(v_star - values["E L"], values["gap_A"] + values["selection_B"])
            self.assertEqual(values["E U"] - v_star, values["selection_A"] + values["gap_B"])
            tight_lower += values["E L"] == v_star
            tight_upper += values["E U"] == v_star
        self.assertGreater(tight_lower, 0)
        self.assertLess(tight_lower, 400)
        self.assertGreater(tight_upper, 0)

    def test_the_bound_is_tight_exactly_when_both_gaps_vanish(self):
        for seed in range(200):
            case = fb.random_instance(seed + 1000)
            values = fb.exact(case["p"], case["A"], case["B"], case["a0"], case["b0"])
            self.assertEqual(values["E L"] == values["V*"], values["gap_A"] == 0 and values["selection_B"] == 0)


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        draw = random.Random(2)
        self.episodes = list(range(30))
        self.costs = {r: {e: 1 + draw.random() for e in self.episodes} for r in ("a0", "a1", "b0", "b1", "b2")}

    def test_l_and_u_split_into_the_calibrated_pair_and_two_regrets(self):
        out = fb.episode_bounds(self.costs, ["a0", "a1"], ["b0", "b1", "b2"], "a0", "b0", self.episodes)
        for i, e in enumerate(self.episodes):
            self.assertAlmostEqual(out["L"][i], out["V0"][i] - out["R_A"][i], places=12)
            self.assertAlmostEqual(out["U"][i], out["V0"][i] + out["R_B"][i], places=12)
            self.assertGreaterEqual(out["R_A"][i], 0)
            self.assertGreaterEqual(out["R_B"][i], 0)
            self.assertLessEqual(out["L"][i], out["U"][i])

    def test_a_missing_or_non_finite_candidate_never_shrinks_the_minimum(self):
        missing = {k: dict(v) for k, v in self.costs.items()}
        del missing["b2"][7]
        with self.assertRaises(fb.IncompleteFamily):
            fb.episode_bounds(missing, ["a0", "a1"], ["b0", "b1", "b2"], "a0", "b0", self.episodes)
        broken = {k: dict(v) for k, v in self.costs.items()}
        broken["a1"][3] = math.nan
        with self.assertRaises(fb.IncompleteFamily):
            fb.episode_bounds(broken, ["a0", "a1"], ["b0", "b1", "b2"], "a0", "b0", self.episodes)
        with self.assertRaises(fb.IncompleteFamily):
            fb.episode_bounds(self.costs, ["a0", "a9"], ["b0"], "a0", "b0", self.episodes)
        with self.assertRaises(ValueError):
            fb.episode_bounds(self.costs, ["a0", "a0"], ["b0"], "a0", "b0", self.episodes)
        with self.assertRaises(ValueError):
            fb.episode_bounds(self.costs, ["a1"], ["b0"], "a0", "b0", self.episodes)

    def test_the_readings_and_the_secondary_bound(self):
        out = fb.episode_bounds(self.costs, ["a0", "a1"], ["b0", "b1", "b2"], "a0", "b0", self.episodes)
        joint = fb.joint_bounds(out, 0.05, 0.05, seed=1, resamples=2000)
        self.assertLessEqual(joint["E_L"]["lower_t"], joint["E_L"]["mean"])
        self.assertGreaterEqual(joint["E_U"]["upper_t"], joint["E_U"]["mean"])
        self.assertIn(joint["reading"], ("supported", "excluded", "undecided", "undecided (tails)"))
        clear = {"L": [-1.0 + 0.001 * i for i in range(40)], "U": [-0.5 + 0.001 * i for i in range(40)]}
        self.assertEqual(fb.joint_bounds(clear, 0.05, 0.05, seed=1, resamples=500)["reading"], "excluded")
        high = {"L": [1.0 + 0.001 * i for i in range(40)], "U": [2.0 + 0.001 * i for i in range(40)]}
        self.assertEqual(fb.joint_bounds(high, 0.05, 0.05, seed=1, resamples=500)["reading"], "supported")
        secondary = fb.simultaneous(self.costs, ["a0", "a1"], ["b0", "b1", "b2"], "a0", "b0", self.episodes, 0.05)
        self.assertLess(secondary["lower"], secondary["upper"])
        self.assertEqual(secondary["statements"], 2 + 1 + 2)

    def test_width_sources_add_up(self):
        sources = fb.width_sources(self.costs, ["b0", "b1", "b2"], "b0", self.episodes)
        out = fb.episode_bounds(self.costs, ["a0", "a1"], ["b0", "b1", "b2"], "a0", "b0", self.episodes)
        self.assertAlmostEqual(sources["mean_regret"], sum(out["R_B"]) / len(self.episodes), places=12)
        self.assertGreaterEqual(sources["selection"], 0)
        self.assertGreaterEqual(sources["ranking_noise"], -1e-12)


class CoverageTests(unittest.TestCase):
    def test_the_one_sided_bounds_cover_at_their_level_on_a_known_population(self):
        # Ten rules with known means; costs are normal around them; the bound on E L should cover V*-side truth.
        draw = random.Random(11)
        means_a, means_b = [1.0, 1.02, 1.05], [1.01, 1.03]
        misses = 0
        trials = 300
        for _ in range(trials):
            episodes = list(range(40))
            common = [draw.gauss(0, 0.3) for _ in episodes]
            costs = {f"a{i}": {e: m + common[e] + draw.gauss(0, 0.02) for e in episodes} for i, m in enumerate(means_a)}
            costs.update({f"b{i}": {e: m + common[e] + draw.gauss(0, 0.02) for e in episodes}
                          for i, m in enumerate(means_b)})
            out = fb.episode_bounds(costs, ["a0", "a1", "a2"], ["b0", "b1"], "a0", "b0", episodes)
            v_star = min(means_a) - min(means_b)
            lower = fb.one_sided(out["L"], 0.025, "lower")
            upper = fb.one_sided(out["U"], 0.025, "upper")
            misses += not (lower <= v_star <= upper)
        self.assertLess(misses / trials, 0.05)


if __name__ == "__main__":
    unittest.main()
