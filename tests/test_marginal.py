"""Decision 0007's marginal identity, checked exactly by enumerating every switch combination."""

from __future__ import annotations

import itertools
import random
import unittest
from fractions import Fraction

from autonomy_lab import marginal as m

GRID = [Fraction(k, 8) for k in range(9)]


def random_cost(seed: int, n: int):
    """An arbitrary cost of the worlds of n opportunities, interactions included."""
    draw = random.Random(seed)
    table = {w: Fraction(draw.randint(0, 40), 8) for w in itertools.product(m.WORLDS, repeat=n)}
    return lambda worlds: table[tuple(worlds)]


class IdentityTests(unittest.TestCase):
    def test_the_derivative_is_the_sum_of_expected_switch_effects_on_the_worked_example(self):
        model = m.ToyModel()
        slope = m.derivative(m.polynomial(model.g, 2))
        for p in GRID:
            terms = m.marginal_terms(model.cost, 2, p)
            self.assertEqual(-m.evaluate(slope, p), sum((t["J0 - J1"] for t in terms), Fraction(0)))
            self.assertEqual(m.unbiased_estimate(model.cost, 2, p), -m.evaluate(slope, p))
            for t in terms:
                self.assertEqual(t["J0 - J1"], t["occupancy"] + t["refresh"] + t["content"])

    def test_the_integral_of_the_marginal_is_the_whole_change(self):
        model = m.ToyModel()
        coefficients = m.polynomial(model.g, 2)
        self.assertEqual(-m.integral(m.derivative(coefficients)), m.expected(model.g, 2, Fraction(0))
                         - m.expected(model.g, 2, Fraction(1)))
        for p in GRID:
            self.assertEqual(m.evaluate(coefficients, p), m.expected(model.g, 2, p))

    def test_independent_enumeration_on_random_costs_with_three_opportunities(self):
        for seed in range(60):
            cost = random_cost(seed, 3)
            g = lambda z: cost(tuple("on" if zi else "off" for zi in z))
            slope = m.derivative(m.polynomial(g, 3))
            for p in (Fraction(0), Fraction(1, 3), Fraction(1)):
                # The derivative of the enumerated expectation by a symmetric difference quotient on the exact
                # cubic equals its exact derivative; the switch effects must add up to it.
                h = Fraction(1, 1000)
                quotient = (m.expected(g, 3, p + h) - m.expected(g, 3, p - h)) / (2 * h)
                self.assertEqual(quotient - h * h * m.derivative(m.derivative(m.derivative(m.polynomial(g, 3))))[0] / 6,
                                 m.evaluate(slope, p))
                terms = m.marginal_terms(cost, 3, p)
                self.assertEqual(-m.evaluate(slope, p), sum((t["J0 - J1"] for t in terms), Fraction(0)))
                for t in terms:
                    self.assertEqual(t["J0 - J1"], t["occupancy"] + t["refresh"] + t["content"])


class CounterexampleTests(unittest.TestCase):
    def test_adding_single_message_effects_misjudges_the_full_change(self):
        model = m.ToyModel()
        whole = m.expected(model.g, 2, Fraction(0)) - m.expected(model.g, 2, Fraction(1))
        local = m.local_sum_at_zero(model.cost, 2)
        self.assertEqual(whole, Fraction(1, 10))
        self.assertEqual(local, Fraction(29, 40))       # seven times the true gain of sending every message

    def test_an_intermediate_budget_beats_both_ends_in_the_worked_example(self):
        model = m.ToyModel()
        f = lambda p: m.expected(model.g, 2, p)
        best = min(GRID, key=f)
        self.assertTrue(0 < best < 1)
        self.assertLess(f(best), min(f(Fraction(0)), f(Fraction(1))))

    def test_the_report_is_exact_and_consistent(self):
        r = m.report()
        self.assertEqual(r["F(0) - F(1)"], r["integral of -F'"])
        for entry in r["minus_derivative"].values():
            self.assertEqual(entry["polynomial"], entry["sum of E[J0 - J1]"])


if __name__ == "__main__":
    unittest.main()
