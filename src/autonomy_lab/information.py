"""Recipient-specific protocol history passed across the policy boundary."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class NoticeKind(str, Enum):
    GRANT = "grant"
    ACK = "ack"
    QUEUE_FEEDBACK = "queue_feedback"
    REQUEST = "request"


@dataclass(frozen=True)
class Notice:
    kind: NoticeKind
    source_us: int
    symbol: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, NoticeKind):
            raise ValueError("unknown protocol notice kind")
        if type(self.source_us) is not int or self.source_us < 0:
            raise ValueError("source_us must be nonnegative integer microseconds")
        if type(self.symbol) is not int or self.symbol < 0:
            raise ValueError("the wire symbol must be a nonnegative integer")


@dataclass(frozen=True)
class Receipt:
    received_us: int
    notice: Notice


@dataclass(frozen=True)
class AgentView:
    node: str
    now_us: int
    receipts: tuple[Receipt, ...]


class Inbox:
    """The delivery layer owns one inbox per recipient. Policies receive snapshots."""

    def __init__(self, node: str) -> None:
        if not isinstance(node, str) or not node.strip():
            raise ValueError("node must be a nonempty string")
        self._node = node
        self._receipts: list[Receipt] = []

    def deliver(self, notice: Notice, received_us: int) -> None:
        if type(received_us) is not int or received_us < notice.source_us:
            raise ValueError("a notice cannot arrive before its source time")
        if self._receipts and received_us < self._receipts[-1].received_us:
            raise ValueError("append deliveries in local arrival order")
        self._receipts.append(Receipt(received_us, notice))

    def snapshot(self, now_us: int) -> AgentView:
        if type(now_us) is not int or now_us < 0:
            raise ValueError("now_us must be nonnegative integer microseconds")
        visible = tuple(receipt for receipt in self._receipts if receipt.received_us <= now_us)
        return AgentView(self._node, now_us, visible)
