"""Exact reviewer oracle for the two-tick, one-frame problem in the research plan."""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class TwoTickCase:
    early_probability: Fraction
    prior_variance: Fraction
    fast_variance: Fraction
    precise_variance: Fraction
    first_weight: Fraction
    second_weight: Fraction
    early_refinement_cost: Fraction
    late_refinement_cost: Fraction

    def __post_init__(self) -> None:
        if not all(isinstance(value, Fraction) for value in vars(self).values()):
            raise ValueError("use exact fractions for every case parameter")
        if not 0 <= self.early_probability <= 1:
            raise ValueError("early_probability must be in [0, 1]")
        if not 0 <= self.precise_variance <= self.fast_variance <= self.prior_variance:
            raise ValueError("variances must satisfy 0 <= precise <= fast <= prior")
        if min(self.first_weight, self.second_weight) <= 0:
            raise ValueError("tracking weights must be positive")
        if min(self.early_refinement_cost, self.late_refinement_cost) < 0:
            raise ValueError("refinement costs must be nonnegative")


@dataclass(frozen=True)
class Losses:
    no_advance_feedback: Fraction
    free_current_queue: Fraction

    @property
    def feedback_value(self) -> Fraction:
        return self.no_advance_feedback - self.free_current_queue


def two_tick_losses(case: TwoTickCase, *, progressive: bool) -> Losses:
    """An action row contains its early-grant and late-grant conditional losses."""
    w1, w2 = case.first_weight, case.second_weight
    fast_early = (w1 + w2) * case.fast_variance
    fast_late = w1 * case.prior_variance + w2 * case.fast_variance
    precise = w1 * case.prior_variance + w2 * case.precise_variance
    rows = [(fast_early, fast_late), (precise, precise)]
    if progressive:
        rows.append((fast_early + case.early_refinement_cost, precise + case.late_refinement_cost))
    p = case.early_probability
    blind = min(p * early + (1 - p) * late for early, late in rows)
    best_early = min(early for early, _ in rows)
    best_late = min(late for _, late in rows)
    return Losses(blind, p * best_early + (1 - p) * best_late)
