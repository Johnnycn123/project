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

Policies are chosen at the dispatch decision. A policy maps the history visible there to an
allowed action, so hidden states with equal histories share one information set and one action.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum
from fractions import Fraction
from itertools import product
from types import MappingProxyType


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
EXCLUSIVE_ACTIONS = (Action.FAST, Action.PRECISE)
PROGRESSIVE_ACTIONS = (*EXCLUSIVE_ACTIONS, Action.PROGRESSIVE)

# Histories visible at the dispatch decision under the two information conditions of REF-001.
NO_ADVANCE_FEEDBACK = MappingProxyType({QueueState.EARLY: (), QueueState.LATE: ()})
FREE_CURRENT_QUEUE = MappingProxyType({state: (("queue_feedback", state.value),) for state in QueueState})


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


def information_sets(views: Mapping[QueueState, object]) -> tuple[tuple[tuple[QueueState, ...], object], ...]:
    """Group the hidden states whose dispatch-time views are equal, in order of first appearance."""
    if set(views) != set(QueueState):
        raise ValueError("give exactly one dispatch-time view per queue state")
    cells: list[tuple[list[QueueState], object]] = []
    for state in QueueState:
        for members, view in cells:
            if view == views[state]:
                members.append(state)
                break
        else:
            cells.append(([state], views[state]))
    return tuple((tuple(members), view) for members, view in cells)


@dataclass(frozen=True)
class Policy:
    """A deterministic rule that reads only the dispatch-time view: one action per information set."""

    rules: tuple[tuple[object, Action], ...]

    @property
    def actions(self) -> tuple[Action, ...]:
        return tuple(action for _, action in self.rules)

    def act(self, view: object) -> Action:
        for seen, action in self.rules:
            if seen == view:
                return action
        raise ValueError("the view lies outside every information set of this policy")


@dataclass(frozen=True)
class Evaluation:
    policy: Policy
    outcomes: tuple[Outcome, ...]
    expected_loss: Fraction


@dataclass(frozen=True)
class Solution:
    """Every deterministic policy of one information condition, in canonical order.

    Policies follow the product order of the information sets, numbered by first appearance over
    ``E`` then ``B``, and of the allowed actions in the order fast, precise, progressive.
    ``optimal`` keeps every policy that attains the minimum, including policies that differ only
    on a zero-probability information set, and ``witness`` is the first of them. A randomisation
    over policies is optimal exactly when it puts all its weight on ``optimal``.
    """

    information_sets: tuple[tuple[QueueState, ...], ...]
    policies: tuple[Evaluation, ...]

    @property
    def optimal_loss(self) -> Fraction:
        return min(entry.expected_loss for entry in self.policies)

    @property
    def optimal(self) -> tuple[Evaluation, ...]:
        best = self.optimal_loss
        return tuple(entry for entry in self.policies if entry.expected_loss == best)

    @property
    def witness(self) -> Evaluation:
        return self.optimal[0]


def solve(problem: TwoTickProblem, views: Mapping[QueueState, object], *, progressive: bool) -> Solution:
    """Price every map from the information sets of ``views`` to the allowed actions exactly."""
    if type(progressive) is not bool:
        raise TypeError("progressive must be True or False")
    cells = information_sets(views)
    actions = PROGRESSIVE_ACTIONS if progressive else EXCLUSIVE_ACTIONS
    policies = []
    for choice in product(actions, repeat=len(cells)):
        policy = Policy(tuple((view, action) for (_, view), action in zip(cells, choice)))
        # Each state is executed from its visible view, never from the hidden state itself.
        outcomes = tuple(run(problem, state, policy.act(views[state])) for state in QueueState)
        expected = sum((problem.probability(outcome.state) * outcome.loss for outcome in outcomes), Fraction(0))
        policies.append(Evaluation(policy, outcomes, expected))
    return Solution(tuple(members for members, _ in cells), tuple(policies))
