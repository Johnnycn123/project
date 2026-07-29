"""Multi-vehicle closed loop on one shared half-duplex channel (STUDY-001).

Each group has a leader that senses its own progress from floor stripes and a follower that keeps a
fixed gap behind it using the leader's messages. All groups and a set of exogenous background stations
share one NET-001 channel through a central arbiter:

* A station with a message sends a REQUEST whose one payload byte is the index of the data length in
  the public length table (the sensing slot and every background length the traffic declares). When
  it arrives, the arbiter decodes that index and queues GRANT, DATA and ACK of the decoded length back
  to back in the one FIFO queue, so the arbiter knows registered transactions, by what their requests
  said, but not requests still waiting to be sent. Every frame pays its airtime.
* A leader keeps one transaction outstanding. It always reserves the slot of the largest message, 13
  bytes, although a coarse result serialises to 11, so that a refinement can replace it in place. Until
  the DATA starts, a newer result or the same frame's refinement replaces the content. When the DATA
  starts, the leader notes the source frame of the message actually on the air: any later result of
  that frame or an older one serves only the leader's own estimate, so each frame is sent at most once
  and never after a newer one. A newer result that comes after the DATA started waits for the
  acknowledgement.
* A leader's CPU runs sensing jobs one at a time, charged the virtual service time of one recorded frame
  of the image's condition bin (never wall-clock time). In replay fidelity the estimate error comes
  from that record; in image fidelity the frame is rendered from the leader's actual position and the
  estimators run on it.
* A leader decides each frame from its local view only: its own transmissions, the grants,
  acknowledgements and feedback delivered to it, its CPU backlog and the brightness of its own image.
* A follower fuses messages by sample time inside a window, once per frame, with an innovation gate,
  and controls at every tick. Leaders track the takt loosely from their own results, so control
  changes later positions, speeds and images.
"""

from __future__ import annotations

import bisect
import hashlib
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property

from . import vision
from .calibration import ServiceProfile, derive_seed
from .channel import Channel, Constant, Frame, FrameKind, Physical
from .enumeration import Action
from .kernel import EventLoop, Phase
from .numeric import ordered_sum

LIGHT_GAIN = {"dark": 10.0, "dim": 25.0, "normal": 130.0, "bright": 220.0}
NOISE_LEVEL = {"clean": 2.0, "noisy": 8.0}
CONTRAST = 0.6
DARK_GAIN = 20.0
FEEDBACKS = ("silent", "uninformative", "quantized", "task", "free", "constant", "masked")
CALENDARS = ("bernoulli", "periodic")
WORLDS = ("off", "on", "mask", "constant")
SYMBOL_ACTION = {0: Action.FAST, 1: Action.PROGRESSIVE, 2: Action.PRECISE}


def _normal(draw) -> float:
    """A unit-variance draw from the platform-stable noise table of ``vision``."""
    return vision.NOISE[int(draw() * len(vision.NOISE))]


@dataclass(frozen=True)
class Traffic:
    """Exogenous background transactions: none, independent (Poisson), periodic or clustered bursts."""

    kind: str = "poisson"
    load: float = 0.35
    payload_min: int = 100
    payload_max: int = 300
    on_ms: float = 25.0
    off_ms: float = 75.0
    stations: int = 4

    def __post_init__(self) -> None:
        if self.kind not in ("none", "poisson", "periodic", "bursty"):
            raise ValueError(f"unknown traffic kind {self.kind!r}")
        if not 0 <= self.load < 1 or not 0 < self.payload_min <= self.payload_max:
            raise ValueError("traffic needs a load in [0, 1) and a valid payload range")


SENSING_SLOT_BYTES = max(vision.message_bytes(path) for path in vision.PATHS)


class LengthCode:
    """The public code of a request: the index of its data length in a table every party knows.

    The arbiter learns a transaction's length only by decoding this index from the request it received.
    A table longer than the request payload can index has no code and is refused.
    """

    def __init__(self, lengths, payload_bytes: int) -> None:
        self.lengths = tuple(sorted(set(lengths)))
        if not self.lengths or self.lengths[0] < 0:
            raise ValueError("the length table needs non-negative lengths")
        if len(self.lengths) > 256 ** payload_bytes:
            raise ValueError(f"{len(self.lengths)} request lengths do not fit a {payload_bytes}-byte request code")
        self._index = {length: index for index, length in enumerate(self.lengths)}

    def encode(self, length: int) -> int:
        if length not in self._index:
            raise ValueError(f"a request for {length} bytes has no code in the public length table")
        return self._index[length]

    def decode(self, symbol: int) -> int:
        return self.lengths[symbol]


@dataclass(frozen=True)
class FleetConfig:
    groups: int = 3
    period_us: int = 10_000
    ticks: int = 400
    warmup_ticks: int = 50
    rate_bits_per_us: int = 1
    overhead_us: int = 40
    header_bytes: int = 10
    request_bytes: int = 1
    feedback_bytes: int = 1
    feedback_lead_us: int = 1_000
    speed_mm_s: float = 500.0
    gap_mm: float = 1500.0
    disturbance_mm_s2: float = 400.0
    disturbance_rho: float = 0.95
    takt_gains: tuple[float, float] = (1.0, 2.0)
    tol_position_mm: float = 10.0
    tol_speed_mm_s: float = 20.0
    control_ref_mm_s2: float = 500.0
    control_max_mm_s2: float = 3000.0
    exposure_s: float = 0.002
    defocus_px: float = 0.5
    zone_mm: tuple[float, float] = (400.0, 1200.0)
    light_mix: tuple[tuple[str, float], ...] = (("dark", 0.15), ("dim", 0.25), ("normal", 0.4), ("bright", 0.2))
    noisy_share: float = 0.5
    window_us: int = 300_000
    gate_sigmas: float = 5.0
    cpu_scale: float = 1.0
    traffic: Traffic = Traffic()

    def __post_init__(self) -> None:
        if self.groups < 1 or self.ticks <= self.warmup_ticks or self.period_us <= 0:
            raise ValueError("need at least one group and more ticks than warm-up ticks")
        if self.cpu_scale <= 0:
            raise ValueError("cpu_scale must be positive")
        self.length_code()

    def length_code(self) -> LengthCode:
        """The request code: the sensing slot and every background payload length the traffic declares."""
        return LengthCode((SENSING_SLOT_BYTES,) + tuple(range(self.traffic.payload_min, self.traffic.payload_max + 1)),
                          self.request_bytes)

    @property
    def physical(self) -> Physical:
        return Physical(self.rate_bits_per_us, self.overhead_us)

    def sample_us(self, group: int, tick: int) -> int:
        """Sample instants spread the groups between control ticks."""
        return tick * self.period_us + (2 * group + 1) * self.period_us // (2 * self.groups)


@dataclass(frozen=True)
class Scenario:
    """Everything exogenous in one episode: identical for every method run on it."""

    namespace: str
    condition: str
    episode: int
    disturbance: tuple[tuple[float, ...], ...]
    zones: tuple[tuple[tuple[float, str, str], ...], ...]
    background: tuple[tuple[int, int, str], ...]
    # A redraw replaces every frame draw from the given tick of each group on; empty means none.
    redrawn_from: tuple[int, ...] = ()
    redraw_key: str = ""

    def _redrawn(self, group: int, tick: int) -> tuple:
        return ("redraw", self.redraw_key) if self.redrawn_from and tick >= self.redrawn_from[group] else ()

    def frame_u(self, group: int, tick: int) -> float:
        return random.Random(derive_seed(self.namespace, self.condition, self.episode, "frame", group, tick,
                                         *self._redrawn(group, tick))).random()

    def image_seed(self, group: int, tick: int) -> int:
        return derive_seed(self.namespace, self.condition, self.episode, "image", group, tick,
                           *self._redrawn(group, tick))


def resample_background(config: FleetConfig, scenario: Scenario, after_us: int, key: object,
                        draw=None) -> Scenario:
    """The scenario with every background arrival after ``after_us`` drawn afresh from the natural process.

    Only the memoryless Poisson stream allows it: its arrivals after any instant are independent of those up
    to it, so keeping the earlier arrivals and redrawing the later ones samples the natural law of the part
    no node has seen yet. The natural stream records an arrival at continuous time t in microsecond int(t),
    so the arrivals recorded at or before ``after_us`` are exactly those with t < after_us + 1. The redraw
    keeps them and restarts the stream at after_us + 1, recording new arrivals in int(t) as well; each new
    microsecond then has its natural probability. Station labels continue the round robin; ``key`` names the
    redraw, and ``draw`` may replace its uniform stream.
    """
    traffic = config.traffic
    if traffic.kind != "poisson" or traffic.load == 0:
        raise ValueError("only a Poisson background can be redrawn after an instant")
    kept = tuple(arrival for arrival in scenario.background if arrival[0] <= after_us)
    if draw is None:
        draw = random.Random(derive_seed(scenario.namespace, scenario.condition, scenario.episode, "resample",
                                         after_us, key)).random
    payloads = range(traffic.payload_min, traffic.payload_max + 1)
    rate = traffic.load / (sum(transaction_airtime(config, b) for b in payloads) / len(payloads))
    horizon, t, count, fresh = config.ticks * config.period_us, float(after_us + 1), len(kept), []
    while True:
        t += -math.log(1 - draw()) / rate
        if t >= horizon:
            break
        fresh.append((int(t), traffic.payload_min + int(draw() * len(payloads)), f"bg{count % traffic.stations}"))
        count += 1
    return replace(scenario, background=kept + tuple(fresh))


def redraw_unseen(config: FleetConfig, scenario: Scenario, group: int, after_us: int, decision_tick: int,
                  key: object) -> Scenario:
    """Keep everything fixed by ``after_us`` and draw afresh what the leader of ``group`` has not seen.

    The leader decides at ``decision_tick``. This redraws the background arrivals after ``after_us``, the
    service and error draw of every frame another group samples after it, the leader's own decided frame and
    later frames, and every group's disturbance innovations after the decision tick. Each has a natural law
    independent of the past given the state at that instant. The leader's own frames sampled between the
    instant and the decision are kept, because its processor backlog already shows their service, and so are
    the disturbances up to the decision, which move the decided frame itself.

    The construction conditions on more than the leader's history, never on less. With ``after_us`` at the
    registration of the leader's latest request, the first-in-first-out channel has already queued every
    grant, data frame and acknowledgement of that transaction, so later arrivals wait behind them: the queue
    the leader meets at the decision is redrawn while its observations stay as they were, unless a newer
    request of its own reaches the air. A redraw is accepted only if it leaves the leader's whole view and
    history unchanged; the accepted redraws are draws of the unseen world under that same history.
    """
    redrawn = resample_background(config, scenario, after_us, key)
    first = [max(0, -(-(after_us + 1 - config.sample_us(g, 0)) // config.period_us)) for g in range(config.groups)]
    first[group] = max(first[group], decision_tick)
    first = tuple(first)
    disturbance = []
    innovation = config.disturbance_mm_s2 * math.sqrt(1 - config.disturbance_rho ** 2)
    for group, series in enumerate(scenario.disturbance):
        draw = random.Random(derive_seed(scenario.namespace, scenario.condition, scenario.episode, "redraw-disturbance",
                                         group, decision_tick, key)).random
        values, w = list(series[:decision_tick + 1]), series[decision_tick]
        for _ in range(decision_tick + 1, len(series)):
            w = config.disturbance_rho * w + innovation * _normal(draw)
            values.append(w)
        disturbance.append(tuple(values))
    return replace(redrawn, disturbance=tuple(disturbance), redrawn_from=first, redraw_key=str(key))


def transaction_airtime(config: FleetConfig, payload: int) -> int:
    phy = config.physical
    return (phy.service_us(config.header_bytes, config.request_bytes) + 2 * phy.service_us(config.header_bytes, 0)
            + phy.service_us(config.header_bytes, payload))


def _background(config: FleetConfig, draw, horizon_us: int) -> list[tuple[int, int, str]]:
    traffic = config.traffic
    if traffic.kind == "none" or traffic.load == 0:
        return []
    payloads = range(traffic.payload_min, traffic.payload_max + 1)
    mean_airtime = sum(transaction_airtime(config, b) for b in payloads) / len(payloads)
    rate = traffic.load / mean_airtime
    payload = lambda: traffic.payload_min + int(draw() * len(payloads))
    found: list[tuple[int, int, str]] = []
    if traffic.kind == "periodic":
        middle = (traffic.payload_min + traffic.payload_max) // 2
        period = transaction_airtime(config, middle) * traffic.stations / traffic.load
        for station in range(traffic.stations):
            t = period * draw()
            while t < horizon_us:
                found.append((int(t), middle, f"bg{station}"))
                t += period
        return sorted(found)
    t = 0.0
    on = traffic.kind != "bursty"
    phase_end = 0.0 if on else -math.log(1 - draw()) * traffic.off_ms * 1000
    boost = 1.0 if traffic.kind == "poisson" else (traffic.on_ms + traffic.off_ms) / traffic.on_ms
    count = 0
    while t < horizon_us:
        if traffic.kind == "bursty" and t >= phase_end:
            on = not on
            phase_end = t - math.log(1 - draw()) * (traffic.on_ms if on else traffic.off_ms) * 1000
            if not on:
                t = phase_end
                continue
        t += -math.log(1 - draw()) / (rate * boost)
        if traffic.kind == "bursty" and t >= phase_end:
            t = phase_end
            continue
        if t < horizon_us:
            found.append((int(t), payload(), f"bg{count % traffic.stations}"))
            count += 1
    return found


def make_scenario(config: FleetConfig, namespace: str, condition: str, episode: int) -> Scenario:
    root = (namespace, condition, episode)
    disturbance, zones = [], []
    track = config.speed_mm_s * config.ticks * config.period_us / 1e6 * 1.5 + 5000.0
    lights, weights = zip(*config.light_mix)
    for group in range(config.groups):
        draw = random.Random(derive_seed(*root, "disturbance", group)).random
        series, w = [], config.disturbance_mm_s2 * _normal(draw)
        innovation = config.disturbance_mm_s2 * math.sqrt(1 - config.disturbance_rho ** 2)
        for _ in range(config.ticks):
            series.append(w)
            w = config.disturbance_rho * w + innovation * _normal(draw)
        disturbance.append(tuple(series))
        draw = random.Random(derive_seed(*root, "zones", group)).random
        start, group_zones = -2000.0, []
        while start < track:
            light = _pick(lights, weights, draw())
            noise = "noisy" if draw() < config.noisy_share else "clean"
            group_zones.append((start, light, noise))
            start += config.zone_mm[0] + (config.zone_mm[1] - config.zone_mm[0]) * draw()
        zones.append(tuple(group_zones))
    draw = random.Random(derive_seed(*root, "background")).random
    background = _background(config, draw, config.ticks * config.period_us)
    return Scenario(namespace, condition, episode, tuple(disturbance), tuple(zones), tuple(background))


def _pick(options, weights, u: float):
    total, accumulated = ordered_sum(weights), 0.0
    for option, weight in zip(options, weights):
        accumulated += weight / total
        if u < accumulated:
            return option
    return options[-1]


# --- vehicles, estimation and control ---------------------------------------------------------


class Vehicle:
    """Piecewise-constant acceleration between control ticks; positions in mm, time in us."""

    __slots__ = ("p", "v", "a", "t")

    def __init__(self, p: float, v: float, t_us: int) -> None:
        self.p, self.v, self.a, self.t = p, v, 0.0, t_us

    def at(self, t_us: int) -> tuple[float, float]:
        dt = (t_us - self.t) / 1e6
        return self.p + self.v * dt + 0.5 * self.a * dt * dt, self.v + self.a * dt

    def set_acceleration(self, t_us: int, a: float) -> None:
        self.p, self.v = self.at(t_us)
        self.t, self.a = t_us, a


class Tracker:
    """Constant-velocity Kalman filter that fuses position measurements by sample time.

    Measurements newer than the anchor are kept sorted and replayed from the anchor at each query, so
    a late arrival is placed where it was sampled. Measurements older than the window are absorbed
    into the anchor; an arrival older than the anchor is dropped as late, and a frame fuses once.
    """

    def __init__(self, t_us: int, p: float, v: float, var_p: float, var_v: float, q: float,
                 window_us: int, gate_sigmas: float) -> None:
        self.anchor = (t_us, p, v, var_p, 0.0, var_v)
        self.q, self.window_us, self.gate = q, window_us, gate_sigmas
        self.pending: list[tuple[int, int, float, float, object]] = []
        self.seen: set = set()
        self.counts = {"fused": 0, "duplicate": 0, "late": 0, "gated": 0}
        self._order = 0
        self.latest_sample_us: int | None = None

    def _predict(self, state, t_us: int):
        t0, x0, x1, p11, p12, p22 = state
        d = (t_us - t0) / 1e6
        if d <= 0:
            return state
        q = self.q
        return (t_us, x0 + x1 * d, x1, p11 + 2 * d * p12 + d * d * p22 + q * d ** 3 / 3,
                p12 + d * p22 + q * d * d / 2, p22 + q * d)

    def _update(self, state, z: float, r: float):
        t, x0, x1, p11, p12, p22 = state
        s = p11 + r
        innovation = z - x0
        if innovation * innovation > self.gate * self.gate * s:
            return state, False
        k0, k1 = p11 / s, p12 / s
        return (t, x0 + k0 * innovation, x1 + k1 * innovation, p11 - k0 * p11, p12 - k0 * p12, p22 - k1 * p12), True

    def add(self, sample_us: int, z: float, r: float, key: object, *, supersede: bool = False) -> str:
        """Fuse a measurement once per key; ``supersede`` lets a refined result replace a pending one."""
        if key in self.seen:
            if supersede:
                for index, entry in enumerate(self.pending):
                    if entry[4] == key:
                        self.pending[index] = (entry[0], entry[1], z, r, key)
                        return "superseded"
            self.counts["duplicate"] += 1
            return "duplicate"
        if sample_us < self.anchor[0]:
            self.counts["late"] += 1
            return "late"
        self.seen.add(key)
        self._order += 1
        bisect.insort(self.pending, (sample_us, self._order, z, r, key))
        self.counts["fused"] += 1
        if self.latest_sample_us is None or sample_us > self.latest_sample_us:
            self.latest_sample_us = sample_us
        return "fused"

    def estimate(self, t_us: int) -> tuple[float, float]:
        horizon = t_us - self.window_us
        while self.pending and self.pending[0][0] <= horizon:
            sample, _, z, r, _ = self.pending.pop(0)
            self.anchor, accepted = self._update(self._predict(self.anchor, sample), z, r)
            if not accepted:
                self.counts["gated"] += 1
        state = self.anchor
        for sample, _, z, r, _ in self.pending:
            if sample > t_us:
                break
            state, _ = self._update(self._predict(state, sample), z, r)
        state = self._predict(state, t_us)
        return state[1], state[2]


def lqr_gains(dt: float, q_position: float, q_speed: float, r: float) -> tuple[float, float]:
    """Gains of u = -K x for the discrete double integrator with cost x'Qx + r u^2."""
    a12, b1, b2 = dt, dt * dt / 2, dt
    p11, p12, p22 = q_position, 0.0, q_speed
    for _ in range(5000):
        # A'PB and B'PB for A = [[1, a12], [0, 1]], B = [b1, b2].
        apb1 = p11 * b1 + p12 * b2
        apb2 = (a12 * p11 + p12) * b1 + (a12 * p12 + p22) * b2
        bpb = b1 * (p11 * b1 + p12 * b2) + b2 * (p12 * b1 + p22 * b2)
        denominator = r + bpb
        n11, n12 = q_position + p11 - apb1 * apb1 / denominator, a12 * p11 + p12 - apb1 * apb2 / denominator
        n22 = q_speed + a12 * a12 * p11 + 2 * a12 * p12 + p22 - apb2 * apb2 / denominator
        converged = abs(n11 - p11) + abs(n12 - p12) + abs(n22 - p22) < 1e-12 * (abs(p11) + abs(p22))
        p11, p12, p22 = n11, n12, n22
        if converged:
            break
    apb1 = p11 * b1 + p12 * b2
    apb2 = (a12 * p11 + p12) * b1 + (a12 * p12 + p22) * b2
    denominator = r + b1 * (p11 * b1 + p12 * b2) + b2 * (p12 * b1 + p22 * b2)
    return apb1 / denominator, apb2 / denominator


# --- feedback encoders and policies -------------------------------------------------------------


class RemainingQuantizer:
    """Registered remaining airtime, counted against fixed thresholds: an ordinary quantiser."""

    def __init__(self, thresholds_us: tuple[int, ...], physical: Physical) -> None:
        if list(thresholds_us) != sorted(thresholds_us) or len(thresholds_us) > 3:
            raise ValueError("up to three increasing thresholds")
        self.thresholds, self.physical = tuple(thresholds_us), physical
        self.alphabet, self.largest = len(thresholds_us) + 1, len(thresholds_us)

    def compose(self, waiting) -> int:
        remaining = registered_backlog(waiting, self.physical)
        return sum(remaining >= threshold for threshold in self.thresholds)


class TaskCoder:
    """Task-cost code for the upcoming sampler: recommends the action its deadline structure favours.

    It predicts how long the registered backlog would hold back a fast result of the target frame and
    recommends precise when that wait already covers the precise path's extra time plus a margin;
    otherwise progressive where allowed, else fast. Symbols: 0 fast, 1 progressive, 2 precise.
    """

    alphabet, largest = 3, 2

    def __init__(self, loop: EventLoop, sample_us: int, times_us: dict, margin_us: int, progressive: bool,
                 physical: Physical) -> None:
        self.loop, self.sample_us, self.times = loop, sample_us, times_us
        self.margin, self.progressive, self.physical = margin_us, progressive, physical

    def compose(self, waiting) -> int:
        ready_fast = self.sample_us + self.times["fast"]
        held_back = max(0, registered_backlog(waiting, self.physical) - (ready_fast - self.loop.now_us))
        if held_back >= self.times["precise"] - self.times["fast"] + self.margin:
            return 2
        return 1 if self.progressive else 0


def registered_backlog(waiting, physical: Physical) -> int:
    """Airtime of waiting frames the arbiter knows of: everything but requests not yet received."""
    return sum(physical.service_us(f.header_bytes, f.payload_bytes) for f in waiting if f.kind is not FrameKind.REQUEST)


@dataclass(frozen=True)
class LocalView:
    """What a leader knows when it decides.

    The routing contract of STUDY-001 and decision 0005: the leader's identity (``group``, its sampling
    phase), its clock, its own history (grant delays, the latest feedback symbol, its last grant and
    acknowledgement, whether a transaction of its own is outstanding, its data frame started or a message
    held), its processor backlog and whether the current image is dark. ``queue_us`` is set only for the
    free-queue reference. ``light``, the simulated light level of the image, is augmented information: only
    STUDY-002's frozen ``table`` rules read it."""

    now_us: int
    dark: bool
    grant_delays_us: tuple[int, ...]
    feedback: tuple[int, int, int] | None
    cpu_backlog_us: int
    queue_us: int | None = None
    group: int = 0
    light: str = ""
    last_grant_us: int | None = None
    last_ack_us: int | None = None
    outstanding: bool = False
    data_started: bool = False
    held: bool = False


LEGAL_FEATURES = ("smoothed_delay_us", "last_delay_us", "cpu_backlog_us", "outstanding", "data_started", "held",
                  "since_grant_us", "since_ack_us")


def legal_features(view: LocalView, alpha: float = 0.5) -> dict:
    """Functions of the leader's own history under the routing contract: the smoothed and latest grant delay,
    its processor backlog, its transaction state, and the time since its last grant and acknowledgement."""
    signal = 0.0
    for delay in view.grant_delays_us:
        signal = alpha * delay + (1 - alpha) * signal
    delays = view.grant_delays_us
    return {"smoothed_delay_us": signal, "last_delay_us": delays[-1] if delays else None,
            "cpu_backlog_us": view.cpu_backlog_us, "outstanding": view.outstanding,
            "data_started": view.data_started, "held": view.held,
            "since_grant_us": None if view.last_grant_us is None else view.now_us - view.last_grant_us,
            "since_ack_us": None if view.last_ack_us is None else view.now_us - view.last_ack_us}


# STUDY-004: the legal features plus the age of the latest broadcast delivered to the leader. The delivery is an
# event of the leader's own history (decision 0005); before the first one, and in arms without a broadcast, the
# age is missing.
RICH_FEATURES = LEGAL_FEATURES + ("feedback_age_us",)


def rich_features(view: LocalView, alpha: float = 0.5) -> dict:
    """``legal_features`` and the time since the latest broadcast reached the leader."""
    values = legal_features(view, alpha)
    values["feedback_age_us"] = None if view.feedback is None else view.now_us - view.feedback[2]
    return values


def linear_tokens(view: LocalView, history_cuts, split: str, interactions=()) -> list[str]:
    """The indicator tokens a ``linear`` policy reads: the leader's group, the class of each named rich feature,
    and, with ``split="symbol"``, the latest delivered symbol (``none`` before the first) and its products with
    the tokens of the features named in ``interactions`` (``group`` names the group token)."""
    values = rich_features(view)
    named = [("group", f"g{view.group}")]
    named += [(name, f"{name}:{feature_class(values[name], cuts)}") for name, cuts in history_cuts]
    tokens = [token for _, token in named]
    if split == "symbol":
        symbol = f"symbol:{view.feedback[0] if view.feedback else 'none'}"
        tokens.append(symbol)
        tokens += [f"{symbol}&{token}" for name, token in named if name in interactions]
    return tokens


def feature_class(value, cuts) -> int:
    """The class of a feature against cut points; a missing value (nothing seen yet) takes the top class."""
    return sum((value if value is not None else float("inf")) >= cut for cut in cuts)


@dataclass(frozen=True)
class Policy:
    """Maps a local view to an action.

    ``kind`` selects the congestion signal: ``history`` (smoothed grant delays), ``quantized`` (latest
    feedback symbol), ``coder`` (follow the recommended action), ``oracle`` (true backlog, reference
    only), ``table`` or ``fixed``. Dark images always take the precise path, whose gate tolerates low
    contrast.

    A ``table`` policy takes ``low`` exactly at the keys listed in ``fast_keys`` and ``high`` elsewhere. A key
    joins the leader's group, its image's light level and the class of its smoothed grant delay against
    ``cuts_us``, then, by ``split``, the latest feedback symbol or the free true-backlog class against
    ``threshold`` (reference only). The light level is augmented information (decision 0005): these are
    STUDY-002's frozen augmented-information rules.

    A ``history_table`` policy reads only the routing contract. Its key joins the leader's group with the
    class of each legal history feature named in ``history_cuts`` (pairs of a feature of ``legal_features``
    and its cut points), then the same ``split``. Two histories of one coarse stratum, group and smoothed
    grant delay class, can thus take different actions.

    An ``action_table`` policy (STUDY-003) reads the same key as a ``history_table`` and maps it through
    ``actions``, pairs of a key and an action name, so a key may take any of the three actions; every other
    key takes ``high``.

    A ``linear`` policy (STUDY-004) scores each alternative to ``high`` from the indicator tokens of
    ``linear_tokens``: ``weights`` lists, per alternative action, its intercept and its token weights, an
    estimate of the change in window cost from taking that action instead of ``high``. It takes the
    alternative with the lowest score when that score is below ``-threshold``, earlier alternatives first on
    ties, and ``high`` otherwise. Its ``history_cuts`` may name every rich feature.
    """

    kind: str
    threshold: float = 0.0
    low: Action = Action.FAST
    high: Action = Action.PRECISE
    alpha: float = 0.5
    fast_keys: tuple[str, ...] = ()
    cuts_us: tuple[float, ...] = ()
    split: str = ""
    history_cuts: tuple[tuple[str, tuple[float, ...]], ...] = ()
    actions: tuple[tuple[str, str], ...] = ()
    weights: tuple = ()
    interactions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ("history", "quantized", "coder", "oracle", "table", "history_table", "action_table",
                             "fixed", "linear"):
            raise ValueError(f"unknown policy kind {self.kind!r}")
        if self.kind == "linear":
            self._check_linear()
            return
        if self.weights or self.interactions:
            raise ValueError("only a linear policy has weights or interactions")
        tables = ("table", "history_table", "action_table")
        if self.split not in ("", "symbol", "queue") or (self.kind not in tables and (self.split or self.fast_keys
                                                                                        or self.cuts_us)):
            raise ValueError("only a table policy has keys, cuts or a split")
        keyed = ("history_table", "action_table")
        if (self.kind in keyed) != bool(self.history_cuts) or (self.kind in keyed and self.cuts_us):
            raise ValueError("a history or action table, and only it, reads history features by their own cut points")
        if (self.kind != "action_table" and self.actions) or (self.kind == "action_table" and self.fast_keys):
            raise ValueError("only an action table maps keys to actions, and it has no fast keys")
        for key, action in self.actions:
            Action(action)
        if len({key for key, _ in self.actions}) != len(self.actions):
            raise ValueError("an action table names each key once")
        unknown = [name for name, _ in self.history_cuts if name not in LEGAL_FEATURES]
        if unknown:
            raise ValueError(f"not a legal history feature: {unknown}")

    def _check_linear(self) -> None:
        if self.split not in ("", "symbol") or self.fast_keys or self.cuts_us or self.actions:
            raise ValueError("a linear policy reads tokens, an optional symbol split and nothing else")
        unknown = [name for name, _ in self.history_cuts if name not in RICH_FEATURES]
        if unknown:
            raise ValueError(f"not a rich history feature: {unknown}")
        if any(name not in ("group", *(n for n, _ in self.history_cuts)) for name in self.interactions):
            raise ValueError("an interaction names the group or a feature the policy reads")
        if self.interactions and self.split != "symbol":
            raise ValueError("interactions are products with the symbol")
        names = [entry[0] for entry in self.weights]
        if len(set(names)) != len(names) or any(Action(name) is self.high for name in names):
            raise ValueError("each alternative to the base action is scored once")
        if self.threshold < 0:
            raise ValueError("the margin is not negative")

    @cached_property
    def _linear_tables(self) -> tuple:
        return tuple((Action(name), float(intercept), dict(table)) for name, intercept, table in self.weights)

    def linear_scores(self, view: LocalView) -> dict:
        """Each alternative's score at ``view``: its intercept plus the weights of the tokens present."""
        tokens = linear_tokens(view, self.history_cuts, self.split, self.interactions)
        scores = {}
        for action, intercept, table in self._linear_tables:
            score = intercept
            for token in tokens:
                score += table.get(token, 0.0)
            scores[action] = score
        return scores

    @property
    def reads_queue(self) -> bool:
        return self.kind == "oracle" or (self.kind in ("table", "history_table", "action_table")
                                         and self.split == "queue")

    @property
    def reads_light(self) -> bool:
        """Whether the rule reads the simulated light level, information beyond the routing contract."""
        return self.kind == "table"

    def _split(self, view: LocalView) -> list[str]:
        if self.split == "symbol":
            return [f"symbol:{view.feedback[0] if view.feedback else 0}"]
        if self.split == "queue":
            return ["high" if view.queue_us >= self.threshold else "low"]
        return []

    def table_key(self, view: LocalView) -> str:
        if self.kind in ("history_table", "action_table"):
            values = legal_features(view, self.alpha)
            parts = [f"g{view.group}", *(f"{name}:{feature_class(values[name], cuts)}"
                                         for name, cuts in self.history_cuts)]
            return "|".join(parts + self._split(view))
        signal = 0.0
        for delay in view.grant_delays_us:
            signal = self.alpha * delay + (1 - self.alpha) * signal
        parts = [f"g{view.group}", view.light, f"smoothed_delay_us:{sum(signal >= cut for cut in self.cuts_us)}"]
        return "|".join(parts + self._split(view))

    def decide(self, view: LocalView, progressive: bool) -> Action:
        if view.dark:
            return Action.PRECISE
        if self.kind == "fixed":
            action = self.low
        elif self.kind in ("table", "history_table"):
            action = self.low if self.table_key(view) in self.fast_keys else self.high
        elif self.kind == "action_table":
            action = Action(dict(self.actions).get(self.table_key(view), self.high.value))
        elif self.kind == "linear":
            action, best = self.high, -self.threshold
            for alternative, score in self.linear_scores(view).items():
                if score < best:
                    action, best = alternative, score
        elif self.kind == "coder":
            action = SYMBOL_ACTION[view.feedback[0]] if view.feedback else self.low
        else:
            if self.kind == "history":
                signal = 0.0
                for delay in view.grant_delays_us:
                    signal = self.alpha * delay + (1 - self.alpha) * signal
            elif self.kind == "quantized":
                signal = view.feedback[0] if view.feedback else 0
            else:
                signal = view.queue_us
            action = self.high if signal >= self.threshold else self.low
        if action is Action.PROGRESSIVE and not progressive:
            return Action.FAST
        return action

    def describe(self) -> dict:
        out = {"kind": self.kind, "threshold": self.threshold, "low": self.low.value, "high": self.high.value,
               "alpha": self.alpha}
        if self.kind == "table":
            out.update(fast_keys=list(self.fast_keys), cuts_us=list(self.cuts_us), split=self.split)
        elif self.kind == "history_table":
            out.update(fast_keys=list(self.fast_keys), split=self.split,
                       history_cuts=[[name, list(cuts)] for name, cuts in self.history_cuts])
        elif self.kind == "action_table":
            out.update(actions=[[key, action] for key, action in self.actions], split=self.split,
                       history_cuts=[[name, list(cuts)] for name, cuts in self.history_cuts])
        elif self.kind == "linear":
            out.update(split=self.split, history_cuts=[[name, list(cuts)] for name, cuts in self.history_cuts],
                       interactions=list(self.interactions),
                       weights=[[name, intercept, [[token, weight] for token, weight in table]]
                                for name, intercept, table in self.weights])
        return out


@dataclass(frozen=True)
class Method:
    """One experimental arm: action set, feedback design and the node policy."""

    name: str
    progressive: bool
    feedback: str
    policy: Policy
    thresholds_us: tuple[int, ...] = ()
    margin_us: int = 0
    oracle: bool = False
    calendar: tuple = ()

    def __post_init__(self) -> None:
        if self.feedback not in FEEDBACKS:
            raise ValueError(f"unknown feedback {self.feedback!r}")
        if self.policy.reads_queue != self.oracle:
            raise ValueError("only the reference arm may read the true queue")
        if self.calendar:
            kind, p = self.calendar
            if kind not in CALENDARS or not 0 <= p <= 1:
                raise ValueError("a calendar is ('bernoulli' or 'periodic', p) with p in [0, 1]")
            if self.feedback in ("silent", "task"):
                raise ValueError("only a broadcast has a sending calendar")

    def describe(self) -> dict:
        out = {"name": self.name, "progressive": self.progressive, "feedback": self.feedback,
               "policy": self.policy.describe(), "thresholds_us": list(self.thresholds_us),
               "margin_us": self.margin_us, "oracle": self.oracle}
        if self.calendar:
            out["calendar"] = [self.calendar[0], self.calendar[1]]
        return out


def calendar_uniform(namespace: str, condition: str, episode: int, group: int, tick: int) -> float:
    """The opportunity's own uniform number (decision 0007): one stable key per opportunity, shared by every
    sending probability, apart from every exogenous stream of the scenario."""
    return random.Random(derive_seed(namespace, condition, episode, "feedback-calendar", group, tick)).random()


def periodic_on(p: float, group: int, tick: int, groups: int) -> bool:
    """A public, evenly spaced calendar of share p, the groups' phases spread over one period."""
    if p <= 0:
        return False
    if p >= 1:
        return True
    phase = round(group / (groups * p))
    return math.floor((tick + phase + 1) * p) > math.floor((tick + phase) * p)


def opportunity_on(method: Method, scenario, group: int, tick: int, groups: int) -> bool:
    """Whether the calendar of ``method`` opens the broadcast opportunity of (group, tick); no calendar opens all."""
    if not method.calendar:
        return True
    kind, p = method.calendar
    if kind == "periodic":
        return periodic_on(p, group, tick, groups)
    return calendar_uniform(scenario.namespace, scenario.condition, scenario.episode, group, tick) < p


# --- the episode ---------------------------------------------------------------------------------


class Cpu:
    """One non-preemptive processor running jobs in submission order."""

    def __init__(self, loop: EventLoop) -> None:
        self.loop = loop
        self.queue: list[tuple[int, object]] = []
        self.busy_until = 0
        self.intervals: list[tuple[int, int]] = []

    def backlog_us(self) -> int:
        """Work still to do: the rest of the running job and every job waiting behind it.

        The running job stays first in ``queue`` until it finishes, so only the jobs behind it are added
        in full; adding it again would count the same work twice.
        """
        remaining = max(0, self.busy_until - self.loop.now_us)
        return remaining + sum(duration for duration, _ in self.queue[1:])

    def submit(self, duration_us: int, done) -> None:
        self.queue.append((duration_us, done))
        if self.busy_until <= self.loop.now_us and len(self.queue) == 1:
            self._start()

    def _start(self) -> None:
        duration, done = self.queue[0]
        start = max(self.loop.now_us, self.busy_until)
        self.busy_until = start + duration
        self.intervals.append((start, self.busy_until))
        self.loop.schedule(self.busy_until, Phase.COMPLETE, lambda: self._finish(done))

    def _finish(self, done) -> None:
        self.queue.pop(0)
        # Publish in SAMPLE, before any dispatch at this microsecond.
        self.loop.schedule(self.loop.now_us, Phase.SAMPLE, done)
        if self.queue:
            self._start()

    def busy_in(self, start_us: int, end_us: int) -> int:
        return sum(max(0, min(b, end_us) - max(a, start_us)) for a, b in self.intervals)


@dataclass
class _Transaction:
    station: str
    receiver: str
    payload: int
    content: object
    request_ready_us: int
    registered: bool = False
    request_start_us: int | None = None
    grant_us: int | None = None
    data_start_us: int | None = None
    data_end_us: int | None = None
    ack_us: int | None = None
    frame: tuple | None = None
    reserved: int | None = None


@dataclass
class _Leader:
    group: int
    vehicle: Vehicle
    tracker: Tracker
    cpu: Cpu
    outstanding: int | None = None
    buffer: tuple | None = None
    held: tuple | None = None
    data_started: bool = False
    sent_frame: int | None = None
    grant_delays: list = field(default_factory=list)
    feedback: tuple | None = None
    last_grant_us: int | None = None
    last_ack_us: int | None = None
    # When the arbiter registered the leader's latest request: its start on the air plus the request's fixed
    # airtime, so a function of what the leader has seen. Everything it observes later about that
    # transaction was queued by then.
    last_registered_us: int | None = None
    frames: dict = field(default_factory=dict)


@dataclass(frozen=True)
class EpisodeResult:
    method: str
    condition: str
    episode: int
    cost: float
    group_costs: tuple[float, ...]
    metrics: dict
    counts: dict
    ledger: dict
    trace: dict | None = None
    decisions: tuple | None = None
    stage_costs: tuple | None = None
    diagnostics: dict | None = None
    cpu_log: tuple | None = None
    feedback_log: dict | None = None


DIAGNOSTIC_DELAY_CUTS_US = (300, 700, 1500, 3000)
FEEDBACK_AGE_EDGES_US = (1100, 2000, 5000, 10_000, 20_000, 40_000)
DIAGNOSTIC_WAIT_EDGES_US = (250, 500, 1000, 2000, 4000, 8000)


def _bucket(value: float, edges) -> int:
    return sum(value >= edge for edge in edges)


class _Diagnostics:
    """Evaluation-only summary of the charged frames, those sampled at or after the warm-up (STUDY-003).

    Per action it counts frames, results declared and failed, which result went on the air or none, and for
    progressive frames whether the refinement was on the air or finished after the coarse result had gone.
    A decision whose rule would have acted otherwise without the delivered feedback symbol counts as changed by
    the message.
    The wait from a frame's first result to the start of its data frame and the delay from sampling to the
    start of its first job are kept as histograms; processor time is split by job and by whether a
    refinement's result reached the air. Decisions are counted by the latest feedback symbol and by the class
    of the smoothed grant delay the leader saw. Nothing here reaches a node.
    """

    def __init__(self, config: FleetConfig, raw: bool = False) -> None:
        self.start = config.warmup_ticks * config.period_us
        self.raw = {"waits_us": {}, "refine_us": []} if raw else None
        self.counts: dict = {}
        self.waits: dict = {}
        self.delays: dict = {}
        self.cpu: dict = {}
        self.by_symbol: dict = {}
        self.by_delay: dict = {}

    def _add(self, table: dict, key: str, amount: int = 1) -> None:
        table[key] = table.get(key, 0) + amount

    @staticmethod
    def classes(view: LocalView) -> dict:
        signal = 0.0
        for delay in view.grant_delays_us:
            signal = 0.5 * delay + 0.5 * signal
        return {"symbol": view.feedback[0] if view.feedback else None,
                "delay": _bucket(signal, DIAGNOSTIC_DELAY_CUTS_US)}

    def frame(self, context: dict) -> None:
        if context["sample_us"] < self.start or context.get("counted"):
            return
        context["counted"] = True
        action = context.get("action")
        name = "skipped" if action is None else action.value
        self._add(self.counts, f"frames|{name}")
        if action is None:
            return
        if context["dark"]:
            self._add(self.counts, f"dark|{name}")
        classes = context.get("classes", {})
        self._add(self.by_symbol, f"{classes.get('symbol')}|{name}")
        self._add(self.by_delay, f"{classes.get('delay')}|{name}")
        if context.get("message_changed"):
            self._add(self.counts, f"message_changed|{name}")
            self._add(self.by_delay, f"{classes.get('delay')}|{name}|message_changed")
        published = {path: at for at, path in context["published"]}
        for path in published:
            self._add(self.counts, f"ready|{name}|{path}")
        for path in context["failed"]:
            self._add(self.counts, f"failed|{name}|{path}")
        sent = context.get("sent")
        self._add(self.counts, f"sent|{name}|{sent[1] if sent else 'none'}")
        if sent and context["published"]:
            first = min(at for at, _ in context["published"])
            wait = sent[0] - first
            histogram = self.waits.setdefault(name, [0] * (len(DIAGNOSTIC_WAIT_EDGES_US) + 1))
            histogram[_bucket(wait, DIAGNOSTIC_WAIT_EDGES_US)] += 1
            self._add(self.counts, f"wait_sum_us|{name}", wait)
            if self.raw is not None:
                self.raw["waits_us"].setdefault(name, []).append(wait)
        starts = context.get("starts", [])
        if starts:
            delay = starts[0][0] - context["sample_us"]
            histogram = self.delays.setdefault(name, [0] * (len(DIAGNOSTIC_WAIT_EDGES_US) + 1))
            histogram[_bucket(delay, DIAGNOSTIC_WAIT_EDGES_US)] += 1
            self._add(self.cpu, f"queue_delay_sum_us|{name}", delay)
        for index, (_, duration) in enumerate(starts):
            job = "precise" if action is Action.PRECISE else ("fast" if index == 0 else "refine")
            self._add(self.cpu, f"busy_us|{name}|{job}", duration)
        if action is Action.PROGRESSIVE and not context["dark"]:
            if "fast" in context["failed"]:
                outcome = "coarse_failed"
            elif sent is None:
                outcome = "not_sent"
            elif sent[1] == "refine":
                outcome = "refined_sent"
            else:
                refined_at = published.get("refine")
                outcome = "coarse_sent_refine_later" if refined_at is not None else "coarse_sent_no_refine"
            self._add(self.counts, f"progressive|{outcome}")
            if len(starts) > 1 and not (sent and sent[1] == "refine"):
                self._add(self.cpu, "refine_off_air_us", starts[1][1])
            if self.raw is not None and len(starts) > 1:
                self.raw["refine_us"].append(starts[1][1])

    def result(self) -> dict:
        out = {"counts": dict(sorted(self.counts.items())), "waits_us": dict(sorted(self.waits.items())),
               "first_job_delay_us": dict(sorted(self.delays.items())), "cpu": dict(sorted(self.cpu.items())),
               "by_symbol": dict(sorted(self.by_symbol.items())), "by_delay": dict(sorted(self.by_delay.items())),
               "wait_edges_us": list(DIAGNOSTIC_WAIT_EDGES_US), "delay_cuts_us": list(DIAGNOSTIC_DELAY_CUTS_US)}
        if self.raw is not None:
            out["raw"] = self.raw
        return out


def run_episode(config: FleetConfig, scenario: Scenario, method: Method, profile: ServiceProfile, *,
                fidelity: str = "replay", trace: bool = False, forced: Mapping | None = None,
                stop_tick: int | None = None, record: bool = False, diagnose: bool | str = False,
                cpu_log: bool = False, opportunity: Mapping | None = None,
                feedback_log: bool = False) -> EpisodeResult:
    """Run one episode.

    The profile decides how results are sent: one with a ``codec`` (STUDY-003's ladder profile) encodes and
    decodes messages with it, and one with ``estimate_frame`` runs its own estimators in image fidelity;
    STUDY-001's service profile has neither and keeps ``vision``'s messages and estimators. The ``free``
    feedback (STUDY-003's diagnostic) hands each leader, at every broadcast opportunity and at no airtime,
    the symbol the quantised broadcast would compose from the registered queue at that instant.
    The ``constant`` feedback (decision 0006's diagnostic M) sends the quantized broadcast at the same
    opportunities, length and charge, and delivers the constant 0 to the leader in place of the symbol.
    ``diagnose`` adds a summary of every charged frame's actions, results ready and sent, refinements in time
    or discarded, waits and processor delays; it reaches no node. ``diagnose="raw"`` also keeps every wait and
    every refinement's service time.

    Conditional replay (STUDY-002) adds three optional hooks, all off by default:

    * ``forced`` maps (group, tick) to an action taken at that decision instead of the policy's choice; the
      leader's view is formed exactly as usual, so only the action differs.
    * ``stop_tick`` ends the run just before that tick's control, so the cost covers ticks before it.
    * ``record`` returns every decision opportunity: its eligibility, the view the policy read, the action,
      a digest of the leader's complete observation log, and, for evaluation only, the true backlog split
      into the frame on the air, frames the arbiter registered and requests not yet received; plus the
      per-tick stage costs of every group. Nothing recorded reaches a node.

    ``cpu_log`` (STUDY-004, evaluation only) returns every frame's decision in sampling order: its group, tick,
    sample time, darkness, the service times drawn for it, whether its coarse stage fails, the action or a skip,
    and each processor job it submitted with its kind, submission, start and duration.

    STUDY-005 (decision 0007) adds a sending calendar to the method: an opportunity whose switch is off is not
    registered, takes no airtime and produces no message. The ``masked`` feedback sends the quantized broadcast on
    its calendar and charges it in full, and delivers nothing to the leader: its last symbol, and that symbol's
    delivery time, stay as they were. ``opportunity`` (evaluation only) sets one opportunity, given by group and
    tick, to a world: ``off``, ``on`` (sent and delivered as usual), ``mask`` (sent and charged, not delivered) or
    ``constant`` (delivered with the symbol 0); every other opportunity follows the calendar. ``feedback_log``
    (evaluation only) returns the opportunities opened, the broadcasts delivered and masked with their waits, and
    the charged decisions by the age of the leader's latest symbol, with those whose action the delivered message
    changed.
    """
    if fidelity not in ("replay", "image"):
        raise ValueError("fidelity is replay or image")
    if stop_tick is not None and not config.warmup_ticks < stop_tick <= config.ticks:
        raise ValueError("stop_tick must lie after the warm-up and within the episode")
    forced = dict(forced or {})
    decisions: list[dict] = []
    logs = [hashlib.sha256() for _ in range(config.groups)]
    log_lengths = [0] * config.groups
    last_observed = [None] * config.groups

    def observed(group: int, *event: object) -> None:
        """An event in leader ``group``'s own history: its frames on the air and what was delivered to it."""
        if record:
            logs[group].update(repr(event).encode("utf-8"))
            log_lengths[group] += 1
            last_observed[group] = event[1]

    loop = EventLoop()
    phy = config.physical
    channel = Channel(loop, phy)
    codec = getattr(profile, "codec", None)
    encode = codec.encode if codec is not None else vision.encode
    decode = codec.decode if codec is not None else vision.decode
    estimate_frame = getattr(profile, "estimate_frame", None)
    if codec is not None and any(codec.message_bytes(path) > SENSING_SLOT_BYTES for path in vision.PATHS):
        raise ValueError("every sensing message must fit the reservation")
    if diagnose not in (False, True, "raw"):
        raise ValueError("diagnose is False, True or 'raw'")
    diagnostics = _Diagnostics(config, raw=diagnose == "raw") if diagnose else None
    jobs_log: list[dict] | None = [] if cpu_log else None
    if opportunity is not None and (opportunity["world"] not in WORLDS or method.feedback in ("silent", "free",
                                                                                              "task")):
        raise ValueError("an opportunity world needs a broadcast and one of off, on, mask or constant")
    forced_world = {} if opportunity is None else {f"fb{opportunity['group']}.{opportunity['tick']}": opportunity["world"]}
    fb_log = {"opportunities": 0, "opened": 0, "delivered": 0, "masked": 0, "wait_us": 0, "delivery_us": 0,
              "age_edges_us": list(FEEDBACK_AGE_EDGES_US), "decisions": {}, "changed": {}} if feedback_log else None
    opened_at: dict = {}
    times = {path: math.ceil(profile.median_service_us(path) * config.cpu_scale) for path in vision.PATHS}
    q = (config.disturbance_mm_s2 * 2.0) ** 2 * 0.2
    v0, dt = config.speed_mm_s, config.period_us / 1e6
    follower_gains = lqr_gains(dt, 1 / config.tol_position_mm ** 2, 1 / config.tol_speed_mm_s ** 2,
                               1 / config.control_ref_mm_s2 ** 2)
    counts = {name: 0 for name in ("frames", "fast", "precise", "progressive", "declared_failures", "results",
                                   "superseded", "refine_replaced", "refine_dropped", "held_sends",
                                   "transactions", "missed_ticks", "skipped_cpu")}
    trace_rows: list[dict] = [] if trace else None
    transactions: dict[int, _Transaction] = {}
    leaders, followers, follower_trackers = [], [], []
    for group in range(config.groups):
        start = 2000.0
        leader_vehicle = Vehicle(start, v0, 0)
        follower_vehicle = Vehicle(start - config.gap_mm, v0, 0)
        own = Tracker(0, start, v0, 1.0, 100.0, q, config.window_us, config.gate_sigmas)
        leaders.append(_Leader(group, leader_vehicle, own, Cpu(loop)))
        followers.append(follower_vehicle)
        follower_trackers.append(Tracker(0, start, v0, 1.0, 100.0, q, config.window_us, config.gate_sigmas))

    next_transaction = [0]
    codes = config.length_code()

    def request(station: str, receiver: str, payload: int, content: object, frame=None) -> int:
        tid = next_transaction[0]
        next_transaction[0] += 1
        transactions[tid] = _Transaction(station, receiver, payload, content, loop.now_us, frame=frame)
        channel.submit(Frame(f"t{tid}.req", FrameKind.REQUEST, station, ("arbiter",), loop.now_us,
                             config.header_bytes, config.request_bytes, Constant(codes.encode(payload))))
        return tid

    def register(tid: int) -> None:
        """The arbiter's side: the reservation comes from the received request alone."""
        t = transactions[tid]
        t.reserved = codes.decode(channel.record(f"t{tid}.req").wire_symbol)
        content = t.content() if callable(t.content) else t.content
        t.registered = True
        now = loop.now_us
        owner = leader_of(t.station)
        if owner is not None:
            owner.last_registered_us = now
        channel.submit(Frame(f"t{tid}.grant", FrameKind.GRANT, "arbiter", (t.station,), now, config.header_bytes, 0,
                             Constant(0)))
        channel.submit(Frame(f"t{tid}.data", FrameKind.DATA, t.station, (t.receiver,), now, config.header_bytes,
                             t.reserved, content))
        channel.submit(Frame(f"t{tid}.ack", FrameKind.ACK, t.receiver, (t.station,), now, config.header_bytes, 0,
                             Constant(0)))

    def replace_data(tid: int, message: tuple) -> None:
        data_id = f"t{tid}.data"
        if channel.record(data_id).registered_us is None:
            # The arbiter queued the frame in this microsecond; its registration runs first if retried.
            loop.schedule(loop.now_us, Phase.SAMPLE, lambda: replace_data(tid, message))
            return
        channel.replace(data_id, message[2])

    def leader_of(station: str):
        return leaders[int(station[6:])] if station.startswith("leader") else None

    def send(leader: _Leader, message: tuple) -> None:
        leader.buffer = message
        leader.data_started = False
        leader.outstanding = request(f"leader{leader.group}", f"follower{leader.group}", vision.message_bytes("precise"),
                                     lambda: leader.buffer[2], frame=message[0])

    def publish(leader: _Leader, frame_id: int, path: str) -> None:
        context = leader.frames[frame_id]
        result = context["results"][path]
        counts["results"] += 1
        if result is None:
            counts["declared_failures"] += 1
            context["failed"].append(path)
            if path == "fast" and context["action"] is Action.PROGRESSIVE:
                context["refine_skipped"] = True
            return
        quality = profile.bin_index(context["bin"])
        leader.tracker.add(context["sample_us"], result, profile.error_variance(path, context["bin"]), frame_id,
                           supersede=True)
        message = (frame_id, path, encode(path, frame_id, context["sample_us"], vision.Estimate(path, result, 0),
                                          quality))
        context["published"].append((loop.now_us, path))
        observed(leader.group, "result", loop.now_us, frame_id, path)
        # Every result serves the leader's own estimate above. On the air, a frame goes at most once and
        # never after a newer one: a result of the frame now or last on the air, or of an older frame,
        # stays local, whether it comes before or after the acknowledgement.
        if leader.sent_frame is not None and frame_id <= leader.sent_frame:
            counts["refine_dropped" if frame_id == leader.sent_frame else "superseded"] += 1
            return
        if leader.outstanding is None:
            send(leader, message)
            return
        if not leader.data_started:
            buffered = leader.buffer[0]
            if frame_id < buffered:
                counts["superseded"] += 1
                return
            counts["refine_replaced" if frame_id == buffered else "superseded"] += 1
            leader.buffer = message
            if transactions[leader.outstanding].registered:
                replace_data(leader.outstanding, message)
            return
        if leader.held is not None:
            if frame_id < leader.held[0]:
                counts["superseded"] += 1
                return
            counts["refine_replaced" if leader.held[0] == frame_id else "superseded"] += 1
        leader.held = message

    def observe(event) -> None:
        name, kind = event.frame_id, event.event
        if "." in name and name.startswith("t"):
            tid, part = name[1:].split(".")
            t = transactions[int(tid)]
            leader = leader_of(t.station)
            if part == "req" and kind == "start":
                t.request_start_us = event.at_us
                if leader is not None:
                    observed(leader.group, "request", event.at_us)
            elif part == "req" and kind == "deliver":
                register(int(tid))
            elif part == "grant" and kind == "deliver":
                t.grant_us = event.at_us
                if leader is not None:
                    observed(leader.group, "grant", event.at_us, t.grant_us - t.request_ready_us)
                    leader.last_grant_us = event.at_us
                    leader.grant_delays.append(t.grant_us - t.request_ready_us)
                    del leader.grant_delays[:-8]
            elif part == "data" and kind == "start":
                t.data_start_us = event.at_us
                if leader is not None:
                    leader.data_started = True
                    # The source frame of the message actually going on the air, read from its bytes.
                    sent_path, leader.sent_frame = decode(channel.record(name).content)[:2]
                    observed(leader.group, "data", event.at_us, leader.sent_frame)
                    context = leader.frames.get(leader.sent_frame)
                    if context is not None:
                        context["sent"] = (event.at_us, sent_path)
            elif part == "data" and kind == "deliver":
                t.data_end_us = event.at_us
                record = channel.record(name)
                if leader is not None and record.delivered_content is not None:
                    path, frame_id, sample_us, position, quality = decode(record.delivered_content)
                    follower_trackers[leader.group].add(
                        sample_us, position, profile.error_variance(path, profile.bin_name(quality)),
                        (leader.group, frame_id))
                    context = leader.frames.get(frame_id)
                    if context is not None:
                        context["delivered"] = (event.at_us, path)
            elif part == "ack" and kind == "deliver":
                t.ack_us = event.at_us
                counts["transactions"] += 1
                if leader is not None:
                    observed(leader.group, "ack", event.at_us)
                    leader.last_ack_us = event.at_us
                    leader.outstanding, leader.buffer, leader.data_started = None, None, False
                    if leader.held is not None:
                        held, leader.held = leader.held, None
                        counts["held_sends"] += 1
                        send(leader, held)
        elif name.startswith("fb") and kind == "deliver":
            group = int(name[2:].split(".")[0])
            world = forced_world.get(name)
            record = channel.record(name)
            if fb_log is not None and name in opened_at:
                fb_log["wait_us"] += record.start_us - opened_at[name]
                fb_log["delivery_us"] += event.at_us - opened_at[name]
            if method.feedback == "masked" or world == "mask":
                # Sent and charged, never handed to the leader: its last symbol and that symbol's time stay.
                if fb_log is not None:
                    fb_log["masked"] += 1
                return
            # The constant-symbol diagnostic sends the quantized broadcast unchanged and hands the leader 0 in
            # place of the symbol it carried; the delivery itself, and its time, stay as they were.
            symbol = 0 if method.feedback == "constant" or world == "constant" else record.wire_symbol
            leaders[group].feedback = (symbol, record.start_us, event.at_us)
            observed(group, "feedback", event.at_us, symbol)
            if fb_log is not None:
                fb_log["delivered"] += 1

    channel.observe(observe)

    for ready, payload, station in scenario.background:
        loop.schedule(ready, Phase.SAMPLE, lambda payload=payload, station=station:
                      request(station, "sink", payload, None))

    def free_symbol(group: int, encoder) -> None:
        symbol = encoder.compose(channel.waiting())
        leaders[group].feedback = (symbol, loop.now_us, loop.now_us)
        observed(group, "feedback", loop.now_us, symbol)

    if method.feedback == "free":
        for group in range(config.groups):
            for tick in range(config.ticks):
                at_us = config.sample_us(group, tick) - config.feedback_lead_us
                if at_us >= 0 and opportunity_on(method, scenario, group, tick, config.groups):
                    loop.schedule(at_us, Phase.DISPATCH,
                                  lambda group=group: free_symbol(group, RemainingQuantizer(method.thresholds_us, phy)))
    elif method.feedback != "silent":
        for group in range(config.groups):
            for tick in range(config.ticks):
                at_us = config.sample_us(group, tick) - config.feedback_lead_us
                if at_us < 0:
                    continue
                frame_id = f"fb{group}.{tick}"
                if fb_log is not None:
                    fb_log["opportunities"] += 1
                world = forced_world.get(frame_id)
                if world == "off" or (world is None and not opportunity_on(method, scenario, group, tick,
                                                                            config.groups)):
                    continue
                if fb_log is not None:
                    fb_log["opened"] += 1
                    opened_at[frame_id] = at_us
                if method.feedback == "uninformative":
                    encoder = Constant(0)
                elif method.feedback in ("quantized", "constant", "masked"):
                    encoder = RemainingQuantizer(method.thresholds_us, phy)
                else:
                    encoder = TaskCoder(loop, config.sample_us(group, tick), times, method.margin_us,
                                        method.progressive, phy)
                channel.submit(Frame(frame_id, FrameKind.FEEDBACK, "arbiter", (f"leader{group}",),
                                     at_us, config.header_bytes, config.feedback_bytes, encoder))

    def conditions_at(group: int, position: float, speed: float) -> vision.Conditions:
        zones = scenario.zones[group]
        index = bisect.bisect_right(zones, (position, "~", "~")) - 1
        _, light, noise = zones[max(index, 0)]
        blur = config.defocus_px + abs(speed) * config.exposure_s / vision.PIXEL_MM
        return vision.Conditions(LIGHT_GAIN[light], CONTRAST, blur, NOISE_LEVEL[noise])

    def sample(group: int, tick: int) -> None:
        leader = leaders[group]
        now = loop.now_us
        position, speed = leader.vehicle.at(now)
        conditions = conditions_at(group, position, speed)
        bin_name = profile.bin_for(conditions)
        service = profile.draw(bin_name, scenario.frame_u(group, tick))
        if fidelity == "replay":
            results = {path: (position + service.error_mm[path] if service.ok[path] else None) for path in vision.PATHS}
        else:
            prior, _ = leader.tracker.estimate(now)
            image = vision.render(position, conditions, scenario.image_seed(group, tick))
            if estimate_frame is not None:
                results = estimate_frame(image, prior)
            else:
                fast_estimate, coarse = vision.fast(image, prior)
                refined = vision.refine(image, coarse, prior)
                precise_estimate = vision.precise(image, prior)
                results = {"fast": fast_estimate.position_mm, "refine": refined.position_mm,
                           "precise": precise_estimate.position_mm}
        counts["frames"] += 1
        leader.frames[tick] = {"sample_us": now, "true_mm": position, "bin": bin_name, "record": service.record,
                               "service_us": {p: math.ceil(service.service_us[p] * config.cpu_scale)
                                              for p in vision.PATHS},
                               "results": results, "dark": conditions.gain < DARK_GAIN, "failed": [],
                               "published": [], "delivered": None, "pending": 0}
        for stale in [k for k, c in leader.frames.items() if k < tick - 50 and not c["pending"]]:
            if trace_rows is not None:
                trace_rows.append({"group": group, "frame": stale, **_frame_row(leader.frames[stale])})
            if diagnostics is not None:
                diagnostics.frame(leader.frames[stale])
            del leader.frames[stale]

    def run_job(leader: _Leader, context: dict, duration: int, done, kind: str) -> None:
        context["pending"] += 1
        # The job starts when the processor has finished everything submitted before it.
        start = max(loop.now_us, leader.cpu.busy_until) + sum(d for d, _ in leader.cpu.queue[1:])
        if diagnostics is not None:
            context.setdefault("starts", []).append((start, duration))
        if jobs_log is not None:
            context["log"]["jobs"].append({"kind": kind, "submit_us": loop.now_us, "start_us": start,
                                           "duration_us": duration})

        def finished():
            context["pending"] -= 1
            done()
        leader.cpu.submit(duration, finished)

    def backlog_parts() -> dict:
        """The true backlog now, for evaluation only: the rest of the frame on the air, the registered frames
        waiting (what the arbiter knows) and the requests waiting to reach the arbiter, in microseconds."""
        in_service = channel.in_service()
        waiting = channel.waiting()
        registered = sum(phy.service_us(f.header_bytes, f.payload_bytes) for f in waiting if f.kind is not FrameKind.REQUEST)
        requests = sum(phy.service_us(f.header_bytes, f.payload_bytes) for f in waiting if f.kind is FrameKind.REQUEST)
        on_air = in_service[1] - loop.now_us if in_service else 0
        return {"total_us": on_air + registered + requests, "on_air_us": on_air, "registered_us": registered,
                "requests_us": requests, "waiting_requests": sum(f.kind is FrameKind.REQUEST for f in waiting),
                "waiting_registered": sum(f.kind is not FrameKind.REQUEST for f in waiting)}

    def decide(group: int, tick: int) -> None:
        leader = leaders[group]
        context = leader.frames[tick]
        if jobs_log is not None:
            context["log"] = {"group": group, "tick": tick, "sample_us": loop.now_us, "dark": context["dark"],
                              "service_us": dict(context["service_us"]),
                              "coarse_fails": context["results"]["fast"] is None, "action": None, "jobs": []}
            jobs_log.append(context["log"])
        if leader.cpu.backlog_us() >= config.period_us:
            # A fixed local rule in every arm: an overloaded processor drops the new frame.
            context["action"] = None
            counts["skipped_cpu"] += 1
            if record:
                decisions.append({"group": group, "tick": tick, "sample_us": loop.now_us, "dark": context["dark"],
                                  "skipped": True, "action": None, "forced": (group, tick) in forced})
            return
        queue = None
        if method.oracle:
            # Reference only: the whole queue, requests not yet received included, at no airtime.
            in_service = channel.in_service()
            queue = sum(phy.service_us(f.header_bytes, f.payload_bytes) for f in channel.waiting()) + (
                in_service[1] - loop.now_us if in_service else 0)
        view = LocalView(loop.now_us, context["dark"], tuple(leader.grant_delays), leader.feedback,
                         leader.cpu.backlog_us(), queue, group, context["bin"].split("-")[0], leader.last_grant_us,
                         leader.last_ack_us, leader.outstanding is not None, leader.data_started,
                         leader.held is not None)
        is_forced = (group, tick) in forced
        action = forced[(group, tick)] if is_forced else method.policy.decide(view, method.progressive)
        if action is Action.PROGRESSIVE and not method.progressive:
            raise ValueError("progressive refinement is not allowed in this arm")
        if record:
            decisions.append({
                "group": group, "tick": tick, "sample_us": loop.now_us, "dark": context["dark"], "skipped": False,
                "action": action.value, "forced": is_forced, "bin": context["bin"],
                "view": {"grant_delays_us": list(view.grant_delays_us), "feedback": view.feedback,
                         "cpu_backlog_us": view.cpu_backlog_us, "outstanding": leader.outstanding is not None,
                         "data_started": leader.data_started, "held": leader.held is not None,
                         "last_grant_us": leader.last_grant_us, "last_ack_us": leader.last_ack_us},
                "history": {"events": log_lengths[group], "digest": logs[group].copy().hexdigest(),
                            "last_us": last_observed[group], "registered_us": leader.last_registered_us},
                "backlog": backlog_parts()})
        context["action"] = action
        if jobs_log is not None:
            context["log"]["action"] = action.value
        context["view"] = {"grant_delays_us": list(view.grant_delays_us), "feedback": view.feedback,
                           "cpu_backlog_us": view.cpu_backlog_us, "queue_us": queue}
        if fb_log is not None and tick >= config.warmup_ticks and not is_forced:
            age = None if view.feedback is None else view.now_us - view.feedback[2]
            cell = "none" if age is None else str(_bucket(age, FEEDBACK_AGE_EDGES_US))
            fb_log["decisions"][cell] = fb_log["decisions"].get(cell, 0) + 1
            if view.feedback is not None and method.policy.decide(replace(view, feedback=None),
                                                                  method.progressive) is not action:
                fb_log["changed"][cell] = fb_log["changed"].get(cell, 0) + 1
        if diagnostics is not None:
            context["classes"] = diagnostics.classes(view)
            if view.feedback is not None and not is_forced:
                # Would the same rule have acted otherwise without the delivered symbol? Evaluation only.
                context["message_changed"] = method.policy.decide(replace(view, feedback=None),
                                                                  method.progressive) is not action
        counts[action.value] += 1
        service = context["service_us"]
        if action is Action.FAST:
            run_job(leader, context, service["fast"], lambda: publish(leader, tick, "fast"), "fast")
        elif action is Action.PRECISE:
            run_job(leader, context, service["precise"], lambda: publish(leader, tick, "precise"), "precise")
        else:
            def coarse_done():
                publish(leader, tick, "fast")
                if not context.get("refine_skipped"):
                    run_job(leader, context, service["refine"], lambda: publish(leader, tick, "refine"), "refine")
            run_job(leader, context, service["fast"], coarse_done, "fast")

    costs = [[] for _ in range(config.groups)]
    ages: list[float] = []
    errors = {"position": [], "speed": [], "control": []}
    last_seen = [None] * config.groups
    takt_kp, takt_kv = config.takt_gains

    def control(tick: int) -> None:
        now = loop.now_us
        for group in range(config.groups):
            leader, follower = leaders[group], followers[group]
            p_hat, v_hat = leader.tracker.estimate(now)
            reference = 2000.0 + v0 * now / 1e6
            u_leader = -takt_kp * (p_hat - reference) - takt_kv * (v_hat - v0)
            u_leader = max(-config.control_max_mm_s2, min(config.control_max_mm_s2, u_leader))
            leader.vehicle.set_acceleration(now, u_leader + scenario.disturbance[group][tick])
            tracker = follower_trackers[group]
            lp_hat, lv_hat = tracker.estimate(now)
            fp, fv = follower.at(now)
            e_hat = (lp_hat - fp - config.gap_mm, lv_hat - fv)
            u = follower_gains[0] * e_hat[0] + follower_gains[1] * e_hat[1]
            u = max(-config.control_max_mm_s2, min(config.control_max_mm_s2, u))
            follower.set_acceleration(now, u)
            lp, lv = leader.vehicle.at(now)
            e_p, e_v = lp - fp - config.gap_mm, lv - fv
            if tick >= config.warmup_ticks:
                costs[group].append((e_p / config.tol_position_mm) ** 2 + (e_v / config.tol_speed_mm_s) ** 2
                                    + (u / config.control_ref_mm_s2) ** 2)
                errors["position"].append(e_p)
                errors["speed"].append(e_v)
                errors["control"].append(u)
                latest = tracker.latest_sample_us
                if latest is not None:
                    ages.append(now - latest)
                if latest == last_seen[group]:
                    counts["missed_ticks"] += 1
            last_seen[group] = tracker.latest_sample_us
            if trace_rows is not None:
                trace_rows.append({"group": group, "tick": tick, "t_us": now, "e_p": e_p, "e_v": e_v, "u": u,
                                   "estimate_mm": lp_hat, "latest_sample_us": tracker.latest_sample_us})

    for tick in range(config.ticks):
        loop.schedule(tick * config.period_us, Phase.CONTROL, lambda tick=tick: control(tick))
        for group in range(config.groups):
            at = config.sample_us(group, tick)
            loop.schedule(at, Phase.SAMPLE, lambda group=group, tick=tick: sample(group, tick))
            loop.schedule(at, Phase.DECIDE, lambda group=group, tick=tick: decide(group, tick))
    end = config.ticks * config.period_us
    if stop_tick is not None:
        # A stopped run ends just before its last tick's control, so that tick is not charged.
        end = stop_tick * config.period_us - 1
    loop.run(end)

    if diagnostics is not None:
        for leader in leaders:
            for context in leader.frames.values():
                diagnostics.frame(context)
    group_costs = tuple(ordered_sum(c) / len(c) if c else 0.0 for c in costs)
    window = (config.warmup_ticks * config.period_us, end)
    ledger = channel.ledger(*window)
    sensing_data = sum(max(0, min(r.end_us or end, window[1]) - max(r.start_us, window[0]))
                       for r in channel.records() if r.start_us is not None and r.frame.kind is FrameKind.DATA
                       and r.frame.source.startswith("leader"))
    ledger_dict = {"window_us": list(window), "data": ledger.data_us, "sensing_data": sensing_data,
                   "feedback": ledger.feedback_us, "grant": ledger.grant_us, "ack": ledger.ack_us,
                   "request": ledger.request_us, "idle": ledger.idle_us,
                   "cpu_busy": [leader.cpu.busy_in(*window) for leader in leaders]}
    for tracker in follower_trackers:
        for key, value in tracker.counts.items():
            counts[f"measurements_{key}"] = counts.get(f"measurements_{key}", 0) + value
    rms = lambda values: math.sqrt(ordered_sum(x * x for x in values) / len(values)) if values else 0.0
    metrics = {"rms_position_mm": rms(errors["position"]), "rms_speed_mm_s": rms(errors["speed"]),
               "rms_control_mm_s2": rms(errors["control"]),
               "max_abs_position_mm": max((abs(e) for e in errors["position"]), default=0.0),
               "mean_age_us": sum(ages) / len(ages) if ages else None,
               "worst_group_cost": max(group_costs),
               "group_failures": sum(any(abs(e) > 3 * config.tol_position_mm for e in errs)
                                     for errs in _group_errors(errors["position"], config.groups))}
    if trace_rows is not None:
        for leader in leaders:
            for frame_id, context in leader.frames.items():
                trace_rows.append({"group": leader.group, "frame": frame_id, **_frame_row(context)})
        def frame_entry(record):
            # A data frame's source identity as its receiver decodes it; a frame still on the air when the
            # episode ends is read from the bytes it started with.
            received = record.delivered_content if isinstance(record.delivered_content, bytes) else None
            carried = received if received is not None else record.content
            path, source_frame, sample_us = (decode(carried)[:3] if isinstance(carried, bytes)
                                             else (None, None, None))
            return {"id": record.frame.frame_id, "kind": record.frame.kind.value, "source": record.frame.source,
                    "receivers": list(record.frame.receivers), "registered_us": record.registered_us,
                    "start_us": record.start_us, "end_us": record.end_us, "delivered_us": record.delivered_us,
                    "wire_symbol": record.wire_symbol, "payload_bytes": record.frame.payload_bytes, "path": path,
                    "source_frame": source_frame, "source_sample_us": sample_us, "received": received is not None}

        trace_document = {"rows": trace_rows, "transactions": [
            {"id": tid, "station": t.station, "frame": t.frame, "request_ready_us": t.request_ready_us,
             "request_start_us": t.request_start_us, "grant_us": t.grant_us, "data_start_us": t.data_start_us,
             "data_end_us": t.data_end_us, "ack_us": t.ack_us, "payload": t.payload, "reserved": t.reserved}
            for tid, t in transactions.items()], "frames": [frame_entry(r) for r in channel.records()]}
    else:
        trace_document = None
    return EpisodeResult(method.name, scenario.condition, scenario.episode, ordered_sum(group_costs) / len(group_costs),
                         group_costs, metrics, counts, ledger_dict, trace_document,
                         tuple(decisions) if record else None, tuple(tuple(c) for c in costs) if record else None,
                         diagnostics.result() if diagnostics is not None else None,
                         tuple(jobs_log) if jobs_log is not None else None, fb_log)


def _group_errors(values: list[float], groups: int) -> list[list[float]]:
    return [values[g::groups] for g in range(groups)]


def _frame_row(context: dict) -> dict:
    return {"sample_us": context["sample_us"], "true_mm": context["true_mm"], "bin": context["bin"],
            "record": context["record"], "action": context.get("action").value if context.get("action") else None,
            "view": context.get("view"), "service_us": context["service_us"],
            "errors_mm": {p: (None if v is None else v - context["true_mm"]) for p, v in context["results"].items()},
            "failed": context["failed"], "published": context["published"], "delivered": context["delivered"]}
