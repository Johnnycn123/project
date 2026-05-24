"""Paid queue feedback on the shared channel: one sensing decision between hidden queue states.

Every value here comes from executing the scenario on :mod:`autonomy_lab.channel`:

* Each hidden state carries its own background frames, registered at their ready times. A cell that
  broadcasts submits its frame before any background frame, so the broadcast wins ties at its fixed
  opportunity, and sends it in every state. The uninformative broadcast carries a constant of the
  same length; the informative one carries the arbiter's queue bit, composed when it starts. The bit
  travels in the payload, so a broadcast must have at least one payload byte.
* The sensing node decides once, in the DECIDE phase of ``decision_us``, by passing its own inbox
  view to a policy. The channel hands it nothing but addressed protocol frames, so only a delivered
  broadcast can separate the states.
* ``fast`` queues the coarse result and ``precise`` the refined one, each when it is ready.
  ``progressive`` queues the coarse result and, when the refined result is ready, replaces it in
  place unless its service has started. Results are published in the SAMPLE phase, before dispatch,
  and the frame is sent once. An estimate needs a payload, so the sensing frame has at least one
  payload byte, an abstract nonempty result until calibration measures real sizes.
* The receiver holds the prior until the sensing frame arrives and its variance afterwards. A control
  tick costs its weight times the held variance; a progressive action adds the state's refinement
  cost. Expected losses weight each state's realised loss by the state's probability.

A policy is a table from dispatch-time views to legal actions. Hidden states whose views are equal
form one information set and receive one action, so every enumerated policy is executable.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from fractions import Fraction
from itertools import product

from .channel import (Channel, ChannelEvent, Constant, Frame, FrameKind, FrameRecord, Ledger, Physical,
                      QueueBit)
from .enumeration import EXCLUSIVE_ACTIONS, PROGRESSIVE_ACTIONS, Action, Policy
from .information import AgentView
from .kernel import EventLoop, Phase


class Protocol(str, Enum):
    SILENT = "silent"
    UNINFORMATIVE = "uninformative"
    QUEUE_BIT = "queue_bit"


def _rational(value: object, name: str) -> Fraction:
    if not isinstance(value, Fraction):
        raise ValueError(f"{name} must be an exact Fraction")
    return value


def _count(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


@dataclass(frozen=True)
class HiddenState:
    name: str
    probability: Fraction
    background: tuple[Frame, ...]
    refinement_cost: Fraction

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("state names must be nonempty strings")
        if not 0 <= _rational(self.probability, "probability") <= 1:
            raise ValueError("state probabilities must lie in [0, 1]")
        if not isinstance(self.background, tuple) or not all(isinstance(f, Frame) for f in self.background):
            raise ValueError("background must be a tuple of frames")
        if _rational(self.refinement_cost, "refinement_cost") < 0:
            raise ValueError("refinement costs must be nonnegative")


@dataclass(frozen=True)
class Broadcast:
    """The arbiter's optional broadcast: one opportunity, one length, two possible payloads."""

    frame_id: str
    source: str
    receivers: tuple[str, ...]
    ready_us: int
    header_bytes: int
    payload_bytes: int
    filler_symbol: int

    def __post_init__(self) -> None:
        # Both payloads share one length, and the queue bit needs a payload byte to travel in.
        for protocol in (Protocol.UNINFORMATIVE, Protocol.QUEUE_BIT):
            self.frame(protocol)

    def frame(self, protocol: Protocol) -> Frame | None:
        protocol = Protocol(protocol)
        if protocol is Protocol.SILENT:
            return None
        content = Constant(self.filler_symbol) if protocol is Protocol.UNINFORMATIVE else QueueBit()
        return Frame(self.frame_id, FrameKind.FEEDBACK, self.source, self.receivers, self.ready_us,
                     self.header_bytes, self.payload_bytes, content)


@dataclass(frozen=True)
class Sensor:
    """The sensing node, the receiver of its frame, and when results become ready."""

    node: str
    receiver: str
    frame_id: str
    header_bytes: int
    payload_bytes: int
    decision_us: int
    fast_ready_us: int
    precise_ready_us: int

    def __post_init__(self) -> None:
        self.result(Action.FAST)
        if self.payload_bytes < 1:
            # Decision 0004: a delivered result updates the receiver's estimate, so it needs content.
            raise ValueError("payload_bytes must be at least 1: a sensing result carries an estimate")
        for name in ("decision_us", "fast_ready_us", "precise_ready_us"):
            _count(getattr(self, name), name)
        if not self.decision_us < self.fast_ready_us <= self.precise_ready_us:
            raise ValueError("results must become ready after the decision, fast no later than precise")

    def result(self, action: Action) -> Frame:
        """The sensing frame as first queued by ``action``; progressive starts with the coarse result."""
        label = "precise" if action is Action.PRECISE else "fast"
        ready = self.precise_ready_us if action is Action.PRECISE else self.fast_ready_us
        return Frame(self.frame_id, FrameKind.DATA, self.node, (self.receiver,), ready,
                     self.header_bytes, self.payload_bytes, label)


@dataclass(frozen=True)
class Estimation:
    prior_variance: Fraction
    fast_variance: Fraction
    precise_variance: Fraction
    tick_weights: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        for field in fields(self)[:3]:
            _rational(getattr(self, field.name), field.name)
        if not 0 <= self.precise_variance <= self.fast_variance <= self.prior_variance:
            raise ValueError("variances must satisfy 0 <= precise <= fast <= prior")
        if not isinstance(self.tick_weights, tuple) or not self.tick_weights:
            raise ValueError("tick_weights must be a nonempty tuple")
        if any(_rational(weight, "tick weight") <= 0 for weight in self.tick_weights):
            raise ValueError("tick weights must be positive")

    def variance(self, label: str) -> Fraction:
        return {"fast": self.fast_variance, "precise": self.precise_variance}[label]


@dataclass(frozen=True)
class Scenario:
    physical: Physical
    states: tuple[HiddenState, ...]
    broadcast: Broadcast
    sensor: Sensor
    estimation: Estimation
    calendars: tuple[tuple[int, ...], ...]
    horizon_us: int

    def __post_init__(self) -> None:
        for name, kind in (("physical", Physical), ("broadcast", Broadcast), ("sensor", Sensor),
                           ("estimation", Estimation)):
            if not isinstance(getattr(self, name), kind):
                raise ValueError(f"{name} must be a {kind.__name__}")
        if not isinstance(self.states, tuple) or not self.states or not all(
                isinstance(state, HiddenState) for state in self.states):
            raise ValueError("states must be a nonempty tuple of hidden states")
        names = [state.name for state in self.states]
        if len(set(names)) != len(names):
            raise ValueError("state names must be distinct")
        if sum(state.probability for state in self.states) != 1:
            raise ValueError("state probabilities must sum to 1")
        reserved = {self.broadcast.frame_id, self.sensor.frame_id}
        if len(reserved) != 2:
            raise ValueError("the broadcast and the sensing frame need distinct ids")
        for state in self.states:
            ids = [frame.frame_id for frame in state.background]
            if len(set(ids)) != len(ids) or reserved & set(ids):
                raise ValueError(f"{state.name}: background frame ids must be distinct and unreserved")
        if _count(self.horizon_us, "horizon_us") < self.sensor.decision_us:
            raise ValueError("the horizon must include the decision")
        if not isinstance(self.calendars, tuple) or not self.calendars:
            raise ValueError("calendars must be a nonempty tuple")
        for calendar in self.calendars:
            if (not isinstance(calendar, tuple) or len(calendar) != len(self.estimation.tick_weights)
                    or any(type(tick) is not int for tick in calendar)
                    or list(calendar) != sorted(set(calendar))
                    or not 0 <= calendar[0] <= calendar[-1] <= self.horizon_us):
                raise ValueError("each calendar needs one increasing tick per weight within the horizon")

    def state(self, name: str) -> HiddenState:
        for state in self.states:
            if state.name == name:
                return state
        raise ValueError(f"unknown state: {name}")


@dataclass(frozen=True)
class TickLoss:
    at_us: int
    weight: Fraction
    available: tuple[str, ...]
    held_variance: Fraction
    loss: Fraction


@dataclass(frozen=True)
class Run:
    """One hidden state executed under one policy: what was sent, seen, chosen and charged."""

    state: str
    protocol: Protocol
    legal_actions: tuple[Action, ...]
    view: AgentView
    action: Action
    frames: tuple[FrameRecord, ...]
    events: tuple[ChannelEvent, ...]
    ticks: tuple[TickLoss, ...]
    refinement_cost: Fraction
    ledger: Ledger

    @property
    def loss(self) -> Fraction:
        return sum((tick.loss for tick in self.ticks), self.refinement_cost)


class _Probe:
    """Records the dispatch-time view and answers with a legal action; used only to find views."""

    def __init__(self) -> None:
        self.views: list[AgentView] = []

    def act(self, view: AgentView) -> Action:
        self.views.append(view)
        return Action.FAST


def _execute(scenario: Scenario, state: HiddenState, protocol: Protocol, policy, calendar: tuple[int, ...],
             legal: tuple[Action, ...], until_us: int):
    loop = EventLoop()
    channel = Channel(loop, scenario.physical)
    broadcast = scenario.broadcast.frame(protocol)
    if broadcast is not None:
        channel.submit(broadcast)
    for frame in state.background:
        channel.submit(frame)
    sensor, estimation = scenario.sensor, scenario.estimation
    chosen: list[tuple[AgentView, Action]] = []
    ticks: list[TickLoss] = []

    def decide() -> None:
        view = channel.view(sensor.node)
        action = policy.act(view)
        if action not in legal:
            raise ValueError(f"{action!r} is not a legal action here")
        chosen.append((view, action))
        channel.submit(sensor.result(action))
        if action is Action.PROGRESSIVE:
            loop.schedule(sensor.precise_ready_us, Phase.SAMPLE,
                          lambda: channel.replace(sensor.frame_id, "precise"))

    def control(at_us: int, weight: Fraction) -> None:
        # An empty delivery tells the receiver a frame arrived but carries no estimate to hold.
        held = [d for d in channel.deliveries(sensor.receiver)
                if d.frame_id == sensor.frame_id and d.content is not None]
        variance = min((estimation.variance(d.content) for d in held), default=estimation.prior_variance)
        ticks.append(TickLoss(at_us, weight, channel.received(sensor.receiver), variance, weight * variance))

    loop.schedule(sensor.decision_us, Phase.DECIDE, decide)
    for at_us, weight in zip(calendar, estimation.tick_weights):
        loop.schedule(at_us, Phase.CONTROL, lambda at_us=at_us, weight=weight: control(at_us, weight))
    loop.run(until_us)
    return channel, chosen, ticks


def decision_view(scenario: Scenario, state_name: str, protocol: Protocol) -> AgentView:
    """The view the sensing node holds when it decides, which no action can influence."""
    probe = _Probe()
    _execute(scenario, scenario.state(state_name), Protocol(protocol), probe, (), PROGRESSIVE_ACTIONS,
             scenario.sensor.decision_us)
    (view,) = probe.views
    return view


def simulate(scenario: Scenario, state_name: str, protocol: Protocol, policy: Policy,
             calendar: tuple[int, ...], *, progressive: bool) -> Run:
    if type(progressive) is not bool:
        raise TypeError("progressive must be True or False")
    if calendar not in scenario.calendars:
        raise ValueError("run a calendar declared by the scenario")
    state, protocol = scenario.state(state_name), Protocol(protocol)
    legal = PROGRESSIVE_ACTIONS if progressive else EXCLUSIVE_ACTIONS
    channel, chosen, ticks = _execute(scenario, state, protocol, policy, calendar, legal, scenario.horizon_us)
    (view, action), = chosen
    cost = state.refinement_cost if action is Action.PROGRESSIVE else Fraction(0)
    return Run(state.name, protocol, legal, view, action, channel.records(), channel.events, tuple(ticks), cost,
               channel.ledger(0, calendar[-1]))


@dataclass(frozen=True)
class InformationSet:
    states: tuple[str, ...]
    view: AgentView


@dataclass(frozen=True)
class Evaluation:
    policy: Policy
    runs: tuple[Run, ...]
    expected_loss: Fraction


@dataclass(frozen=True)
class Cell:
    """Every deterministic policy of one protocol and action set, in canonical order.

    Information sets are numbered by first appearance over the scenario's states, actions are
    ordered fast, precise, progressive, and policies follow the product of the two. ``optimal``
    keeps every minimiser and ``witness`` is the first.
    """

    protocol: Protocol
    progressive: bool
    calendar: tuple[int, ...]
    information_sets: tuple[InformationSet, ...]
    policies: tuple[Evaluation, ...]

    @property
    def optimal_loss(self) -> Fraction:
        return min(entry.expected_loss for entry in self.policies)

    @property
    def optimal(self) -> tuple[Evaluation, ...]:
        return tuple(entry for entry in self.policies if entry.expected_loss == self.optimal_loss)

    @property
    def witness(self) -> Evaluation:
        return self.optimal[0]


def solve_cell(scenario: Scenario, protocol: Protocol, *, progressive: bool, calendar: tuple[int, ...]) -> Cell:
    protocol = Protocol(protocol)
    sets: list[tuple[list[str], AgentView]] = []
    for state in scenario.states:
        view = decision_view(scenario, state.name, protocol)
        for members, seen in sets:
            if seen == view:
                members.append(state.name)
                break
        else:
            sets.append(([state.name], view))
    legal = PROGRESSIVE_ACTIONS if progressive else EXCLUSIVE_ACTIONS
    evaluations = []
    for choice in product(legal, repeat=len(sets)):
        policy = Policy(tuple((view, action) for (_, view), action in zip(sets, choice)))
        runs = tuple(simulate(scenario, state.name, protocol, policy, calendar, progressive=progressive)
                     for state in scenario.states)
        expected = sum((state.probability * run.loss for state, run in zip(scenario.states, runs)), Fraction(0))
        evaluations.append(Evaluation(policy, runs, expected))
    information = tuple(InformationSet(tuple(members), view) for members, view in sets)
    return Cell(protocol, progressive, calendar, information, tuple(evaluations))


@dataclass(frozen=True)
class Comparison:
    """Optimal expected losses of the three protocols under one action set and calendar.

    Positive ``broadcast_cost`` means sending the uninformative broadcast hurts. Positive
    ``information_gain`` means the queue bit beats the filler of equal length, and positive
    ``net_gain`` means it beats silence; the net gain is the information gain minus the cost.
    ``optional_value`` is what a protocol that may stay silent gains over silence.
    """

    silent: Fraction
    uninformative: Fraction
    queue_bit: Fraction

    @property
    def broadcast_cost(self) -> Fraction:
        return self.uninformative - self.silent

    @property
    def information_gain(self) -> Fraction:
        return self.uninformative - self.queue_bit

    @property
    def net_gain(self) -> Fraction:
        return self.silent - self.queue_bit

    @property
    def optional_loss(self) -> Fraction:
        return min(self.silent, self.queue_bit)

    @property
    def optional_value(self) -> Fraction:
        return self.silent - self.optional_loss


@dataclass(frozen=True)
class CalendarResult:
    calendar: tuple[int, ...]
    cells: tuple[Cell, ...]

    def cell(self, protocol: Protocol, *, progressive: bool) -> Cell:
        for cell in self.cells:
            if (cell.protocol, cell.progressive) == (Protocol(protocol), progressive):
                return cell
        raise ValueError("no such cell")

    def comparison(self, *, progressive: bool) -> Comparison:
        return Comparison(*(self.cell(protocol, progressive=progressive).optimal_loss for protocol in Protocol))

    @property
    def interaction(self) -> Fraction:
        """How much refinement lowers the value of optional feedback: V_exclusive - V_progressive."""
        return (self.comparison(progressive=False).optional_value
                - self.comparison(progressive=True).optional_value)


def run_experiment(scenario: Scenario) -> tuple[CalendarResult, ...]:
    """All six cells for every calendar: two action sets times three protocols."""
    return tuple(
        CalendarResult(calendar, tuple(solve_cell(scenario, protocol, progressive=progressive, calendar=calendar)
                                       for progressive in (False, True) for protocol in Protocol))
        for calendar in scenario.calendars
    )
