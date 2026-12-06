"""Independent enumeration of deterministic two-tick sensing policies.

The solver shares only the problem definition with the analytic reference and never imports it.
It rebuilds every conditional loss from the timing convention of REF-001:

* The first grant carries a result in time for tick 1 in queue state ``E`` and only for tick 2
  in state ``B``. The fast result can reach tick 1 at the earliest and the precise result tick 2.
  A result is ready at a grant exactly when its earliest tick does not exceed the grant's tick.
* An exclusive path sends its single result once, at the later of those two ticks. An unready
  result therefore leaves at a later opportunity that still reaches tick 2.
* The progressive action sends, at the first grant, the ready result with the lowest variance and
  pays the refinement cost of the realised queue state.
* Each tick is charged its weight times the variance held at that tick: the prior until the
  delivery arrives, then the delivered result's variance.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from fractions import Fraction


class QueueState(str, Enum):
    """Hidden queue state, named after the tick that its first grant reaches."""

    EARLY = "E"
    LATE = "B"


class Result(str, Enum):
    FAST = "fast"
    PRECISE = "precise"


class Action(str, Enum):
    FAST = "fast"
    PRECISE = "precise"
    PROGRESSIVE = "progressive"


TICKS = (1, 2)
FIRST_GRANT_TICK = {QueueState.EARLY: 1, QueueState.LATE: 2}
EARLIEST_TICK = {Result.FAST: 1, Result.PRECISE: 2}


@dataclass(frozen=True)
class TwoTickProblem:
    """Case parameters under the same names as the versioned two-tick input."""

    early_probability: Fraction
    prior_variance: Fraction
    fast_variance: Fraction
    precise_variance: Fraction
    first_weight: Fraction
    second_weight: Fraction
    early_refinement_cost: Fraction
    late_refinement_cost: Fraction

    def __post_init__(self) -> None:
        if not all(isinstance(getattr(self, field.name), Fraction) for field in fields(self)):
            raise ValueError("every parameter must be an exact Fraction")
        if not 0 <= self.early_probability <= 1:
            raise ValueError("early_probability must lie in [0, 1]")
        if not 0 <= self.precise_variance <= self.fast_variance <= self.prior_variance:
            raise ValueError("variances must satisfy 0 <= precise <= fast <= prior")
        if min(self.first_weight, self.second_weight) <= 0:
            raise ValueError("tick weights must be positive")
        if min(self.early_refinement_cost, self.late_refinement_cost) < 0:
            raise ValueError("refinement costs must be nonnegative")

    def probability(self, state: QueueState) -> Fraction:
        p = self.early_probability
        return {QueueState.EARLY: p, QueueState.LATE: 1 - p}[state]

    def variance(self, result: Result) -> Fraction:
        return {Result.FAST: self.fast_variance, Result.PRECISE: self.precise_variance}[result]

    def refinement_cost(self, state: QueueState) -> Fraction:
        return {QueueState.EARLY: self.early_refinement_cost,
                QueueState.LATE: self.late_refinement_cost}[state]


@dataclass(frozen=True)
class Outcome:
    """One action executed in one hidden state, with its loss charged tick by tick."""

    state: QueueState
    action: Action
    delivered: Result
    delivery_tick: int
    tick_losses: tuple[Fraction, ...]
    refinement_cost: Fraction

    @property
    def loss(self) -> Fraction:
        return sum(self.tick_losses, self.refinement_cost)


def run(problem: TwoTickProblem, state: QueueState, action: Action) -> Outcome:
    state, action = QueueState(state), Action(action)
    grant = FIRST_GRANT_TICK[state]
    if action is Action.PROGRESSIVE:
        ready = [result for result in Result if EARLIEST_TICK[result] <= grant]
        # Equal variances give equal losses; the later, more refined stage is reported.
        delivered = min(ready, key=lambda result: (problem.variance(result), -EARLIEST_TICK[result]))
        arrival = grant
    else:
        delivered = Result(action.value)
        arrival = max(grant, EARLIEST_TICK[delivered])
    held = problem.variance(delivered)
    weights = (problem.first_weight, problem.second_weight)
    tick_losses = tuple(weight * (held if arrival <= tick else problem.prior_variance)
                        for tick, weight in zip(TICKS, weights))
    cost = problem.refinement_cost(state) if action is Action.PROGRESSIVE else Fraction(0)
    return Outcome(state, action, delivered, arrival, tick_losses, cost)
