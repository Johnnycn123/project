"""One non-preemptive, half-duplex channel shared by every direction and frame kind.

The channel runs on the virtual clock of :mod:`autonomy_lab.kernel` under the NET-001 contract:

* A frame with ``h`` header and ``b`` payload bytes occupies the channel for
  ``g + ceil(8 (h + b) / R)`` microseconds, which must be positive. Control and data frames of
  equal size pay the same airtime.
* Receivers read content from the payload alone; header, overhead and the sender's own records carry
  none (decision 0004). An empty payload has one encoding, so a protocol frame without payload
  delivers the wire symbol 0 whatever constant its sender preset, and an empty data frame delivers
  no application content while its label stays in the frame record. A payload of ``b`` bytes carries
  a symbol as its unsigned value, which must fit in ``8 b`` bits: one byte carries 255 but not 256.
  The two-valued queue bit therefore needs at least one payload byte.
* A submitted frame enters the single FIFO queue in the SAMPLE phase of its ready microsecond.
  Frames that become ready together keep the order in which they were submitted.
* When the channel is free, the DISPATCH phase starts the head of the queue. Service occupies the
  left-closed, right-open interval ``[start, end)`` and is never preempted. The payload is fixed
  when service starts: a feedback frame composes its symbol from the requests registered and
  waiting at that moment, and a waiting frame may have its content replaced in place until then
  by a callback running on the loop.
* At ``end`` the COMPLETE phase frees the channel and the DELIVER phase hands the frame to every
  receiver with zero propagation delay. Protocol frames reach the receiver's inbox as notices whose
  source time is the start of service; data frames reach its delivery log. Control at the same
  microsecond runs after DELIVER and may use the frame.

Every event names the frame it concerns and the phase in which it was executed, so summaries can
be traced back to frame identities and replayed in order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from enum import Enum

from .information import AgentView, Inbox, Notice, NoticeKind
from .kernel import EventLoop, Phase


class FrameKind(str, Enum):
    DATA = "data"
    FEEDBACK = "feedback"
    GRANT = "grant"
    ACK = "ack"
    REQUEST = "request"


NOTICE_KINDS = {
    FrameKind.FEEDBACK: NoticeKind.QUEUE_FEEDBACK,
    FrameKind.GRANT: NoticeKind.GRANT,
    FrameKind.ACK: NoticeKind.ACK,
    FrameKind.REQUEST: NoticeKind.REQUEST,
}


def _count(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a nonempty string")
    return value


@dataclass(frozen=True)
class Physical:
    """Positive integer rate in bits per microsecond and a fixed per-frame overhead."""

    rate_bits_per_us: int
    overhead_us: int

    def __post_init__(self) -> None:
        if type(self.rate_bits_per_us) is not int or self.rate_bits_per_us <= 0:
            raise ValueError("rate_bits_per_us must be a positive integer")
        _count(self.overhead_us, "overhead_us")

    def service_us(self, header_bytes: int, payload_bytes: int) -> int:
        bits = 8 * (_count(header_bytes, "header_bytes") + _count(payload_bytes, "payload_bytes"))
        duration = self.overhead_us - (-bits // self.rate_bits_per_us)
        if duration <= 0:
            raise ValueError("every frame must occupy the channel for a positive time")
        return duration


@dataclass(frozen=True)
class Constant:
    """A notice symbol the sender presets, independent of the queue.

    It reaches receivers only through the payload: from an empty payload they read 0 whatever the
    preset is, and the preset stays in the sender's records.
    """

    symbol: int

    def __post_init__(self) -> None:
        _count(self.symbol, "symbol")

    @property
    def alphabet(self) -> int:
        """How many different symbols this content can emit: one, known in advance."""
        return 1

    @property
    def largest(self) -> int:
        """The largest symbol this content can emit."""
        return self.symbol

    def compose(self, waiting: tuple[Frame, ...]) -> int:
        return self.symbol


@dataclass(frozen=True)
class QueueBit:
    """One bit set when another request is registered and waiting as this frame starts."""

    @property
    def alphabet(self) -> int:
        """How many different symbols this content can emit: 0 and 1."""
        return 2

    @property
    def largest(self) -> int:
        return 1

    def compose(self, waiting: tuple[Frame, ...]) -> int:
        return int(bool(waiting))


@dataclass(frozen=True)
class Frame:
    """A frame as submitted. Data frames carry a label; protocol frames carry a composer."""

    frame_id: str
    kind: FrameKind
    source: str
    receivers: tuple[str, ...]
    ready_us: int
    header_bytes: int
    payload_bytes: int
    content: object = None

    def __post_init__(self) -> None:
        _name(self.frame_id, "frame_id")
        if not isinstance(self.kind, FrameKind):
            raise ValueError("unknown frame kind")
        _name(self.source, "source")
        if not isinstance(self.receivers, tuple) or not self.receivers:
            raise ValueError("receivers must be a nonempty tuple of distinct nodes")
        for receiver in self.receivers:
            _name(receiver, "receiver")
        if len(set(self.receivers)) != len(self.receivers):
            raise ValueError("receivers must be a nonempty tuple of distinct nodes")
        if self.source in self.receivers:
            raise ValueError("a frame cannot be addressed to its own source")
        for name in ("ready_us", "header_bytes", "payload_bytes"):
            _count(getattr(self, name), name)
        _check_content(self.kind, self.content, self.payload_bytes)


def _is_encoder(content: object) -> bool:
    """A protocol payload source: a symbol count, its largest symbol and ``compose(waiting)``."""
    alphabet, largest = getattr(content, "alphabet", None), getattr(content, "largest", None)
    return (callable(getattr(content, "compose", None)) and type(alphabet) is int and alphabet >= 1
            and type(largest) is int and largest >= 0)


def _check_content(kind: FrameKind, content: object, payload_bytes: int) -> None:
    if kind is FrameKind.DATA:
        if isinstance(content, bytes):
            if not content or len(content) > payload_bytes:
                raise ValueError("a data message must be nonempty and fit in the payload")
        elif content is not None:
            _name(content, "data content")
        return
    if not _is_encoder(content) or (kind is not FrameKind.FEEDBACK and not isinstance(content, Constant)):
        raise ValueError("protocol frames need a constant symbol; only feedback may carry a dynamic encoder")
    if payload_bytes == 0:
        if content.alphabet > 1:
            raise ValueError(f"content with {content.alphabet} possible symbols needs a payload byte; "
                             "an empty payload delivers only the symbol 0")
        return
    if content.largest.bit_length() > 8 * payload_bytes:
        raise ValueError(f"symbol {content.largest} needs {content.largest.bit_length()} bits, "
                         f"but {payload_bytes} payload byte(s) hold {8 * payload_bytes}")


def wire_symbol(symbol: int, payload_bytes: int) -> int:
    """The unsigned value receivers read from a protocol payload: 0 from an empty one."""
    if _count(payload_bytes, "payload_bytes") == 0:
        return 0
    if _count(symbol, "symbol").bit_length() > 8 * payload_bytes:
        raise ValueError(f"symbol {symbol} does not fit in {payload_bytes} payload byte(s)")
    return symbol


def application_content(frame: Frame) -> object:
    """What a data frame hands its receivers: its label, or nothing from an empty payload."""
    return frame.content if frame.payload_bytes else None


@dataclass(frozen=True)
class Delivery:
    """A data frame as its receiver got it; ``content`` is ``None`` when the payload was empty."""

    frame_id: str
    delivered_us: int
    content: object


@dataclass(frozen=True)
class ChannelEvent:
    """One executed step. ``wire_symbol`` marks what a protocol frame put on the wire as it started;
    ``value`` holds the sender-side content named by a replacement."""

    at_us: int
    phase: Phase
    event: str
    frame_id: str
    receiver: str | None = None
    value: object = None
    wire_symbol: int | None = None


@dataclass(frozen=True)
class FrameRecord:
    """A frame as submitted, the content it carried, what receivers got, and its timing.

    ``frame.content`` and ``content`` keep the sender's preset or label, for diagnosis;
    ``replacements`` lists each in-place change with its time, so the two differ only after one.
    ``wire_symbol`` is the value a protocol frame's receivers read and ``delivered_content`` what a
    data frame handed them, empty for an empty payload. ``None`` marks a step not yet taken.
    """

    frame: Frame
    content: object
    registered_us: int | None
    start_us: int | None
    end_us: int | None
    delivered_us: int | None
    wire_symbol: int | None
    delivered_content: object
    replacements: tuple[tuple[int, object], ...]


@dataclass(frozen=True)
class Ledger:
    """Busy time by frame kind and idle time within ``[start_us, end_us)``."""

    start_us: int
    end_us: int
    data_us: int
    feedback_us: int
    grant_us: int
    ack_us: int
    request_us: int
    idle_us: int

    def busy_us(self, kind: FrameKind) -> int:
        return getattr(self, f"{FrameKind(kind).value}_us")


@dataclass(eq=False)
class _Entry:
    submitted: Frame
    frame: Frame
    registered_us: int | None = None
    start_us: int | None = None
    finish_us: int | None = None
    end_us: int | None = None
    delivered_us: int | None = None
    wire_symbol: int | None = None
    delivered_content: object = None
    replacements: list[tuple[int, object]] = field(default_factory=list)


class Channel:
    """The shared medium, its FIFO queue, and what each receiver has been handed so far."""

    def __init__(self, loop: EventLoop, physical: Physical) -> None:
        if not isinstance(physical, Physical):
            raise TypeError("physical must be a Physical")
        self._loop = loop
        self._physical = physical
        self._entries: dict[str, _Entry] = {}
        self._waiting: list[_Entry] = []
        self._busy: _Entry | None = None
        self._inboxes: dict[str, Inbox] = {}
        self._data: dict[str, list[Delivery]] = {}
        self._received: dict[str, list[str]] = {}
        self._events: list[ChannelEvent] = []
        self._observers: list = []

    @property
    def events(self) -> tuple[ChannelEvent, ...]:
        return tuple(self._events)

    def submit(self, frame: Frame) -> None:
        """Queue ``frame`` at its ready time. Submit before that microsecond's SAMPLE phase."""
        if not isinstance(frame, Frame):
            raise TypeError("submit requires a Frame")
        if frame.frame_id in self._entries:
            raise ValueError(f"duplicate frame id: {frame.frame_id}")
        self._physical.service_us(frame.header_bytes, frame.payload_bytes)
        # Frames validate on construction; checking again keeps an altered frame out of the queue.
        _check_content(frame.kind, frame.content, frame.payload_bytes)
        entry = _Entry(frame, frame)
        self._loop.schedule(frame.ready_us, Phase.SAMPLE, lambda: self._register(entry))
        self._entries[frame.frame_id] = entry

    def replace(self, frame_id: str, content: object) -> bool:
        """Swap a waiting frame's content in place. Returns False once its service has started.

        Call it from a callback running on the loop, whose phase the event records; a refined result
        is published in the SAMPLE phase of its ready time, as in ``loop.schedule(ready_us,
        Phase.SAMPLE, lambda: channel.replace(frame_id, content))``. While the loop is paused no
        phase is executing, so the call is refused before anything changes.
        """
        if self._loop.phase is None:
            raise RuntimeError("replace a frame from a callback on the loop, such as the SAMPLE phase "
                               "that publishes the new content, not while the loop is paused")
        entry = self._entries.get(frame_id)
        if entry is None or entry.registered_us is None:
            raise ValueError(f"frame {frame_id!r} is not registered")
        _check_content(entry.frame.kind, content, entry.frame.payload_bytes)
        if entry.start_us is not None:
            self._log("keep", entry, value=content)
            return False
        entry.frame = replace(entry.frame, content=content)
        entry.replacements.append((self._loop.now_us, content))
        self._log("replace", entry, value=content)
        return True

    def observe(self, callback) -> None:
        """Call ``callback(event)`` as each event is recorded, inside the callback that executes it.

        Observers act for the parties named in the event: a receiver reacting to a delivery, or a
        source to its own transmission. Reacting to a start must not submit a frame for the same
        microsecond, whose SAMPLE phase has passed.
        """
        if not callable(callback):
            raise TypeError("observers must be callable")
        self._observers.append(callback)

    def waiting(self) -> tuple[Frame, ...]:
        """Frames registered and not yet started, in service order. Reference-only: it is the queue
        state that a free full-queue oracle would read, beyond any node's legal history."""
        return tuple(entry.frame for entry in self._waiting)

    def in_service(self) -> tuple[Frame, int] | None:
        """The frame on the air and its finishing time, if any. Reference-only like ``waiting``."""
        return None if self._busy is None else (self._busy.frame, self._busy.finish_us)

    def view(self, node: str) -> AgentView:
        """The node's own protocol history up to now, as a policy may read it."""
        return self._inbox(node).snapshot(self._loop.now_us)

    def deliveries(self, receiver: str) -> tuple[Delivery, ...]:
        return tuple(self._data.get(receiver, ()))

    def received(self, receiver: str) -> tuple[str, ...]:
        """Identities of every frame, data or protocol, delivered to ``receiver`` so far."""
        return tuple(self._received.get(receiver, ()))

    def records(self) -> tuple[FrameRecord, ...]:
        return tuple(self._record(entry) for entry in self._entries.values())

    def record(self, frame_id: str) -> FrameRecord:
        """The record of one submitted frame."""
        entry = self._entries.get(frame_id)
        if entry is None:
            raise ValueError(f"frame {frame_id!r} was not submitted")
        return self._record(entry)

    @staticmethod
    def _record(entry: _Entry) -> FrameRecord:
        return FrameRecord(entry.submitted, entry.frame.content, entry.registered_us, entry.start_us, entry.end_us,
                           entry.delivered_us, entry.wire_symbol, entry.delivered_content, tuple(entry.replacements))

    def ledger(self, start_us: int = 0, end_us: int | None = None) -> Ledger:
        """Account a window that has already elapsed, counting partial service up to its end."""
        end = self._loop.now_us if end_us is None else end_us
        if type(start_us) is not int or type(end) is not int or not 0 <= start_us <= end <= self._loop.now_us:
            raise ValueError("the window must satisfy 0 <= start <= end <= now")
        busy = dict.fromkeys(FrameKind, 0)
        for entry in self._entries.values():
            if entry.start_us is not None:
                overlap = min(entry.finish_us, end) - max(entry.start_us, start_us)
                busy[entry.frame.kind] += max(overlap, 0)
        idle = end - start_us - sum(busy.values())
        return Ledger(start_us, end, **{f"{kind.value}_us": busy[kind] for kind in FrameKind}, idle_us=idle)

    def _inbox(self, node: str) -> Inbox:
        if node not in self._inboxes:
            self._inboxes[node] = Inbox(node)
        return self._inboxes[node]

    def _log(self, event: str, entry: _Entry, receiver: str | None = None, value: object = None,
             wire_symbol: int | None = None) -> None:
        phase = self._loop.phase
        if phase is None:
            raise RuntimeError("channel events are recorded only inside loop callbacks")
        logged = ChannelEvent(self._loop.now_us, phase, event, entry.frame.frame_id, receiver, value, wire_symbol)
        self._events.append(logged)
        for observer in self._observers:
            observer(logged)

    def _at(self, phase: Phase, callback) -> None:
        self._loop.schedule(self._loop.now_us, phase, callback)

    def _register(self, entry: _Entry) -> None:
        entry.registered_us = self._loop.now_us
        self._waiting.append(entry)
        self._log("register", entry)
        self._at(Phase.DISPATCH, self._dispatch)

    def _dispatch(self) -> None:
        if self._busy is not None or not self._waiting:
            return
        entry = self._waiting.pop(0)
        frame = entry.frame
        if frame.kind is not FrameKind.DATA:
            composed = frame.content.compose(tuple(waiting.frame for waiting in self._waiting))
            if type(composed) is not int or not 0 <= composed <= frame.content.largest:
                raise ValueError(f"encoder returned {composed!r}, outside its declared symbols")
            entry.wire_symbol = wire_symbol(composed, frame.payload_bytes)
        entry.start_us = self._loop.now_us
        entry.finish_us = entry.start_us + self._physical.service_us(frame.header_bytes, frame.payload_bytes)
        self._busy = entry
        self._log("start", entry, wire_symbol=entry.wire_symbol)
        self._loop.schedule(entry.finish_us, Phase.COMPLETE, lambda: self._complete(entry))

    def _complete(self, entry: _Entry) -> None:
        self._busy = None
        entry.end_us = self._loop.now_us
        self._log("complete", entry)
        self._at(Phase.DELIVER, lambda: self._deliver(entry))
        self._at(Phase.DISPATCH, self._dispatch)

    def _deliver(self, entry: _Entry) -> None:
        now = self._loop.now_us
        entry.delivered_us = now
        frame = entry.frame
        if frame.kind is FrameKind.DATA:
            entry.delivered_content = application_content(frame)
        for receiver in frame.receivers:
            if frame.kind is FrameKind.DATA:
                self._data.setdefault(receiver, []).append(Delivery(frame.frame_id, now, entry.delivered_content))
            else:
                notice = Notice(NOTICE_KINDS[frame.kind], entry.start_us, entry.wire_symbol)
                self._inbox(receiver).deliver(notice, now)
            self._received.setdefault(receiver, []).append(frame.frame_id)
            self._log("deliver", entry, receiver=receiver)


@dataclass(frozen=True)
class TickSnapshot:
    """Frame identities each receiver holds when a control step runs at ``at_us``."""

    at_us: int
    available: tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class Trace:
    frames: tuple[FrameRecord, ...]
    events: tuple[ChannelEvent, ...]
    ticks: tuple[TickSnapshot, ...]
    ledger: Ledger


def run_trace(physical: Physical, frames: Iterable[Frame], control_ticks_us: Iterable[int],
              end_us: int) -> Trace:
    """Replay fixed frames in their stable order, observe each control tick, and stop at ``end_us``."""
    frames, ticks = tuple(frames), tuple(control_ticks_us)
    if type(end_us) is not int or end_us < 0:
        raise ValueError("the observation must end at a nonnegative integer microsecond")
    if any(type(tick) is not int for tick in ticks) or list(ticks) != sorted(set(ticks)):
        raise ValueError("control ticks must be strictly increasing integers")
    if ticks and not 0 <= ticks[0] <= ticks[-1] <= end_us:
        raise ValueError("control ticks must lie in the observation window")
    loop = EventLoop()
    channel = Channel(loop, physical)
    for frame in frames:
        channel.submit(frame)
    receivers = sorted({receiver for frame in frames for receiver in frame.receivers})
    snapshots: list[TickSnapshot] = []

    def observe() -> None:
        snapshots.append(TickSnapshot(loop.now_us, tuple((r, channel.received(r)) for r in receivers)))

    for tick in ticks:
        loop.schedule(tick, Phase.CONTROL, observe)
    loop.run(end_us)
    return Trace(channel.records(), channel.events, tuple(snapshots), channel.ledger(0, end_us))
