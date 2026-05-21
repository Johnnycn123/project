"""A deterministic virtual clock. Time is an integer number of microseconds."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum
from heapq import heappop, heappush
from itertools import count


class Phase(IntEnum):
    COMPLETE = 0
    DELIVER = 1
    SAMPLE = 2
    DECIDE = 3
    CONTROL = 4
    DISPATCH = 5


@dataclass(order=True, frozen=True)
class _Event:
    at_us: int
    phase: Phase
    sequence: int
    callback: Callable[[], None] = field(compare=False)


class EventLoop:
    """Run callbacks in (time, phase, insertion order), including the horizon."""

    def __init__(self) -> None:
        self._now_us = 0
        self._phase: Phase | None = None
        self._sequence = count()
        self._events: list[_Event] = []
        self._running = False
        self._failed = False

    @property
    def now_us(self) -> int:
        return self._now_us

    @property
    def phase(self) -> Phase | None:
        """Phase of the callback being executed, or ``None`` while the loop is paused between runs."""
        return self._phase if self._running else None

    def _check_time(self, at_us: int) -> None:
        if type(at_us) is not int or at_us < self._now_us:
            raise ValueError("time must be integer microseconds at or after now")
        if self._failed:
            raise RuntimeError("a failed callback invalidated this run")

    def schedule(self, at_us: int, phase: Phase, callback: Callable[[], None]) -> None:
        self._check_time(at_us)
        if not isinstance(phase, Phase) or not callable(callback):
            raise TypeError("schedule requires a Phase and a callable")
        if at_us == self._now_us and self._phase is not None and phase < self._phase:
            raise ValueError("cannot schedule into a completed phase at the same time")
        heappush(self._events, _Event(at_us, phase, next(self._sequence), callback))

    def run(self, until_us: int) -> None:
        self._check_time(until_us)
        if self._running:
            raise RuntimeError("run cannot be nested")
        self._running = True
        try:
            while self._events and self._events[0].at_us <= until_us:
                event = heappop(self._events)
                self._now_us, self._phase = event.at_us, event.phase
                event.callback()
            if until_us > self._now_us:
                self._now_us, self._phase = until_us, None
        except BaseException:
            # A callback may have partly mutated a plant or resource before raising.
            self._failed = True
            raise
        finally:
            self._running = False
