"""Statistics of conditional action ranking against known truth, and the three errors the design must catch."""

import math
import random
import unittest
from fractions import Fraction as F

from autonomy_lab import conditional_stats as cs

PLAN = cs.TwoState(F(1), F(1, 2), F(1, 4))         # the research plan's case: an expected flip at p = 1/2
NO_FLIP = cs.TwoState(F(1), F(3, 4), F(1, 4))      # both states favour the precise path
STRATA = {"s1": 0.25, "s2": 0.75}                  # Pr(E | stratum)


def design(case, noise, seed=1, episodes=200, per_episode=20):
    counts, differences = cs.two_state_sample(case, STRATA, episodes, per_episode, noise, seed)
    return counts, differences, cs.stratified(counts, differences, ["s1", "s2"], ["E", "B"], tau=0.02, alpha=0.05,
                                              min_units=5)


class BenchmarkTests(unittest.TestCase):
    def test_the_two_state_case_is_hand_computable(self):
        self.assertEqual((PLAN.difference("E"), PLAN.difference("B")), (F(-1, 4), F(1, 4)))
        self.assertEqual(PLAN.threshold(), F(1, 2))
        self.assertEqual(PLAN.expected(F(1, 2)), 0)
        self.assertEqual(PLAN.expected(F(3, 4)), F(-1, 8))
        # Free knowledge of the state is worth min(p d_E, (1 - p) d_B) = 1/8 at p = 1/2 (research plan).
        d_e, d_b = -PLAN.difference("E"), PLAN.difference("B")
        self.assertEqual(min(F(1, 2) * d_e, F(1, 2) * d_b), F(1, 8))
        self.assertEqual((NO_FLIP.difference("E"), NO_FLIP.difference("B"), NO_FLIP.threshold()),
                         (F(1, 4), F(1, 2), None))

    def test_no_flip_is_reported_as_no_flip(self):
        _, _, result = design(NO_FLIP, noise=0.1)
        self.assertEqual({c["verdict"] for c in result["cells"].values()}, {cs.PRECISE_BETTER})
        self.assertEqual({s["status"] for s in result["strata"].values()}, {cs.EXCLUDED})
        self.assertEqual(result["mass"][cs.CONFIRMED], 0.0)

    def test_a_known_expected_flip_is_found_with_its_masses(self):
        _, _, result = design(PLAN, noise=0.1)
        cells = result["cells"]
        for s in STRATA:
            with self.subTest(stratum=s):
                self.assertEqual(cells[(s, "E")]["verdict"], cs.FAST_BETTER)
                self.assertEqual(cells[(s, "B")]["verdict"], cs.PRECISE_BETTER)
                self.assertLess(abs(cells[(s, "E")]["mean"] + 0.25), 4 * cells[(s, "E")]["se"])
                self.assertEqual(result["strata"][s]["status"], cs.CONFIRMED)
                self.assertAlmostEqual(result["strata"][s]["class_share"]["E"], STRATA[s], delta=0.02)
        self.assertAlmostEqual(result["mass"][cs.CONFIRMED], 1.0)
        # Stratum s1 is blind-precise and reverses in E; s2 is blind-fast and reverses in B: 1/2 * 1/4 each.
        self.assertAlmostEqual(result["reversal_mass"], 0.25, delta=0.02)

    def test_single_noisy_flips_are_not_an_expected_flip(self):
        counts, differences, result = design(NO_FLIP, noise=1.0)
        negative = sum(d < 0 for d in differences.values()) / len(differences)
        self.assertGreater(negative, 0.2)   # many single suffixes favour the fast path ...
        self.assertEqual(result["mass"][cs.CONFIRMED], 0.0)   # ... but no stratum reverses in expectation
        self.assertNotIn(cs.FAST_BETTER, {c["verdict"] for c in result["cells"].values()})


class ErrorTests(unittest.TestCase):
    def test_collapsing_a_key_history_feature_manufactures_a_flip_that_the_full_history_does_not_show(self):
        # D depends on a history feature h alone; the backlog class merely correlates with h.
        draw = random.Random(7)
        coarse_counts, fine_counts, coarse_d, fine_d = {}, {}, {}, {}
        for e in range(300):
            coarse, fine = {}, {}
            for _ in range(20):
                h = draw.random() < 0.5
                q = "high" if draw.random() < (0.9 if h else 0.1) else "low"
                coarse[("all", q)] = coarse.get(("all", q), 0) + 1
                fine[(h, q)] = fine.get((h, q), 0) + 1
            coarse_counts[e], fine_counts[e] = coarse, fine
            for (h, q) in fine:
                fine_d[(e, h, q)] = (-1.0 if h else 1.0) + draw.gauss(0, 0.2)
            for (_, q) in coarse:
                # One uniform draw among the episode's opportunities of that class.
                hs = [h for (h, qq), n in fine.items() if qq == q for _ in range(n)]
                h = hs[draw.randrange(len(hs))]
                coarse_d[(e, "all", q)] = (-1.0 if h else 1.0) + draw.gauss(0, 0.2)
        coarse = cs.stratified(coarse_counts, coarse_d, ["all"], ["low", "high"], tau=0.02, alpha=0.05, min_units=5)
        fine = cs.stratified(fine_counts, fine_d, [False, True], ["low", "high"], tau=0.02, alpha=0.05, min_units=5)
        self.assertEqual(coarse["strata"]["all"]["status"], cs.CONFIRMED)
        self.assertEqual({s["status"] for s in fine["strata"].values()}, {cs.EXCLUDED})
        # Claims about identical full histories come only from redraws that keep the history; a redraw that
        # changes it is refused rather than pooled.
        same = {"view": {"a": 1}, "history": {"digest": "x"}}
        records = [dict(same, decision=0, draw=0, backlog_us=0, D=-1.0),
                   dict(same, decision=0, draw=1, backlog_us=5000, D=1.0, history={"digest": "y"})]
        with self.assertRaisesRegex(cs.IntegrityError, "another history"):
            cs.identical_history(records)

    def test_one_favourable_suffix_is_never_a_fast_better_cell(self):
        counts = {0: {("s", "high"): 3}, 1: {("s", "low"): 2}}
        result = cs.stratified(counts, {(0, "s", "high"): -5.0, (1, "s", "low"): 2.0}, ["s"], ["low", "high"],
                               tau=0.02, alpha=0.05, min_units=5)
        self.assertEqual(result["cells"][("s", "high")]["verdict"], cs.EMPTY)
        self.assertEqual(result["strata"]["s"]["status"], cs.POSSIBLE)

    def test_a_class_no_episode_reaches_reports_its_denominators_instead_of_failing(self):
        # The review's case: ten episodes, each with one opportunity in (s, low) and D = 1; nothing in (s, high).
        counts = {e: {("s", "low"): 1} for e in range(10)}
        result = cs.stratified(counts, {(e, "s", "low"): 1.0 for e in range(10)}, ["s"], ["low", "high"],
                               tau=0.06, alpha=0.05, min_units=10)
        low, high = result["cells"][("s", "low")], result["cells"][("s", "high")]
        self.assertEqual((low["units"], low["support"], low["mean"], low["verdict"]), (10, "ok", 1.0, cs.PRECISE_BETTER))
        self.assertEqual((high["units"], high["opportunities"], high["support"], high["mean"], high["low"],
                          high["verdict"], high["mass"]), (0, 0, "empty", None, None, cs.EMPTY, 0.0))
        stratum = result["strata"]["s"]
        # The frozen rule: a stratum with a class short of units is neither confirmed nor excluded.
        self.assertEqual((stratum["status"], stratum["pooled_mean"], stratum["class_share"]),
                         (cs.POSSIBLE, 1.0, {"low": 1.0, "high": 0.0}))
        self.assertEqual((result["episodes"], result["opportunities"], result["support_counts"]),
                         (10, 10, {"ok": 1, "low": 0, "empty": 1}))
        # Low support keeps its mean and says so; an empty sample has no estimate at all.
        few = cs.stratified({e: {("s", "low"): 2} for e in range(3)}, {(e, "s", "low"): 0.5 for e in range(3)},
                            ["s"], ["low", "high"], tau=0.06, alpha=0.05, min_units=10)
        self.assertEqual((few["cells"][("s", "low")]["support"], few["cells"][("s", "low")]["mean"],
                          few["cells"][("s", "low")]["verdict"]), ("low", 0.5, cs.EMPTY))
        nothing = cs.stratified({}, {}, ["s"], ["low", "high"], tau=0.06, alpha=0.05, min_units=10)
        self.assertEqual((nothing["episodes"], nothing["strata"]["s"]["mass"], nothing["identifiable_range"]),
                         (0, None, None))

    def test_finer_cells_merge_into_coarser_ones_with_the_episode_as_the_unit(self):
        # Two light levels inside one coarse stratum, one branch each per episode: the merged estimate weighs
        # each branch by the opportunities it stands for.
        counts = {0: {("a|x", "low"): 3, ("b|x", "low"): 1}, 1: {("a|x", "low"): 1, ("b|x", "low"): 1}}
        sums = {0: {("a|x", "low"): 3 * 2.0, ("b|x", "low"): 1 * 6.0}, 1: {("a|x", "low"): 1.0, ("b|x", "low"): 3.0}}
        merged_counts, merged_sums = cs.merge_cells(counts, sums, lambda cell: (cell[0].split("|")[1], cell[1]))
        self.assertEqual(merged_counts, {0: {("x", "low"): 4}, 1: {("x", "low"): 2}})
        self.assertEqual(merged_sums, {0: {("x", "low"): 12.0}, 1: {("x", "low"): 4.0}})
        result = cs.stratified_sums(merged_counts, merged_sums, ["x"], ["low", "high"], tau=0.06, alpha=0.05,
                                    min_units=1)
        self.assertAlmostEqual(result["cells"][("x", "low")]["mean"], 16.0 / 6.0)
        with self.assertRaisesRegex(cs.IntegrityError, "outside the design"):
            cs.stratified_sums(counts, sums, ["x"], ["low", "high"], tau=0.06, alpha=0.05, min_units=1)

    def test_a_lost_paired_row_stops_the_estimate(self):
        counts, differences = cs.two_state_sample(PLAN, STRATA, 20, 10, 0.1, 3)
        lost = dict(differences)
        lost.pop(next(iter(lost)))
        with self.assertRaisesRegex(cs.IntegrityError, "1 planned branches are missing"):
            cs.stratified(counts, lost, ["s1", "s2"], ["E", "B"], tau=0.02, alpha=0.05, min_units=5)
        extra = dict(differences)
        extra[(99, "s1", "E")] = 0.0
        with self.assertRaisesRegex(cs.IntegrityError, "1 are not planned"):
            cs.stratified(counts, extra, ["s1", "s2"], ["E", "B"], tau=0.02, alpha=0.05, min_units=5)
        broken = dict(differences)
        broken[next(iter(broken))] = math.nan
        with self.assertRaisesRegex(cs.IntegrityError, "no finite"):
            cs.stratified(counts, broken, ["s1", "s2"], ["E", "B"], tau=0.02, alpha=0.05, min_units=5)


class FullHistoryTests(unittest.TestCase):
    def records(self, low, high, n=20, seed=0):
        draw = random.Random(seed)
        same = {"view": {"delays": [1, 2]}, "history": {"digest": "abc", "events": 9}}
        return [dict(same, decision=0, draw=i, backlog_us=0 if i % 2 else 4000,
                     D=(low if i % 2 else high) + draw.gauss(0, 0.1)) for i in range(n)]

    def classify(self, backlog):
        return "high" if backlog >= 1000 else "low"

    def test_opposite_expected_rankings_under_one_history_are_confirmed(self):
        flip = cs.full_history({0: self.records(-1.0, 1.0)}, ["low", "high"], self.classify, tau=0.02, alpha=0.05,
                               min_draws=5)
        same = cs.full_history({0: self.records(0.5, 1.0)}, ["low", "high"], self.classify, tau=0.02, alpha=0.05,
                               min_draws=5)
        self.assertEqual(flip["rows"][0]["status"], cs.CONFIRMED)
        self.assertEqual(flip["rows"][0]["cells"]["low"]["share"], 0.5)
        self.assertEqual(same["rows"][0]["status"], cs.EXCLUDED)
        self.assertEqual(flip["counts"][cs.CONFIRMED], 1)

    def test_intervals_have_their_reference_values(self):
        low, high = cs.clopper_pearson(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.3085, places=3)
        low, high = cs.clopper_pearson(5, 10)
        self.assertAlmostEqual(low, 0.1871, places=3)
        self.assertAlmostEqual(high, 0.8129, places=3)
        estimate = cs.ratio([(1.0, 2.0), (1.0, 4.0), (2.0, 6.0)])
        self.assertAlmostEqual(estimate.estimate, 3.0)
        self.assertEqual(estimate.units, 3)


if __name__ == "__main__":
    unittest.main()
