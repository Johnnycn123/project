import unittest
from dataclasses import replace

from autonomy_lab.channel import (Channel, Constant, Frame, FrameKind, Physical, QueueBit, application_content,
                                  run_trace, wire_symbol)
from autonomy_lab.information import NoticeKind
from autonomy_lab.kernel import EventLoop, Phase


PHY = Physical(8, 0)


def data(frame_id, source, receiver, ready, payload=2, header=1, content=None):
    return Frame(frame_id, FrameKind.DATA, source, (receiver,), ready, header, payload, content)


A = data("A", "node_a", "receiver_a", 1)
B = data("B", "node_b", "receiver_b", 2)


def feedback(content, ready=0, frame_id="F", payload=1):
    return Frame(frame_id, FrameKind.FEEDBACK, "arbiter", ("node_a", "node_b"), ready, 1, payload, content)


def timing(trace_or_records):
    records = getattr(trace_or_records, "frames", trace_or_records)
    return {r.frame.frame_id: (r.registered_us, r.start_us, r.end_us, r.delivered_us) for r in records}


def available(trace):
    return {snapshot.at_us: dict(snapshot.available) for snapshot in trace.ticks}


def accounts(ledger):
    return ledger.data_us, ledger.feedback_us, ledger.grant_us, ledger.ack_us, ledger.idle_us


def run(frames, until, physical=PHY):
    loop = EventLoop()
    channel = Channel(loop, physical)
    for frame in frames:
        channel.submit(frame)
    loop.run(until)
    return loop, channel


class HandTraceTests(unittest.TestCase):
    """The two NET-001 acceptance traces: R = 8 bit/us, g = 0, one header byte per frame."""

    def test_without_feedback_both_data_frames_meet_their_ticks(self):
        trace = run_trace(PHY, (A, B), (4, 8), 8)
        self.assertEqual(timing(trace), {"A": (1, 1, 4, 4), "B": (2, 4, 7, 7)})
        self.assertEqual(available(trace), {
            4: {"receiver_a": ("A",), "receiver_b": ()},
            8: {"receiver_a": ("A",), "receiver_b": ("B",)},
        })
        self.assertEqual(accounts(trace.ledger), (6, 0, 0, 0, 2))

    def test_feedback_at_zero_pushes_a_past_its_tick_and_b_onto_its_tick(self):
        trace = run_trace(PHY, (feedback(QueueBit()), A, B), (4, 8), 8)
        self.assertEqual(timing(trace), {"F": (0, 0, 2, 2), "A": (1, 2, 5, 5), "B": (2, 5, 8, 8)})
        ticks = available(trace)
        self.assertEqual((ticks[4]["receiver_a"], ticks[8]["receiver_a"]), ((), ("A",)))
        self.assertEqual((ticks[4]["receiver_b"], ticks[8]["receiver_b"]), ((), ("B",)))
        self.assertEqual(ticks[4]["node_a"], ("F",))
        self.assertEqual(accounts(trace.ledger), (6, 2, 0, 0, 0))

    def test_uninformative_payload_of_equal_length_keeps_every_interval(self):
        informative = run_trace(PHY, (feedback(QueueBit()), A, B), (4, 8), 8)
        for symbol in (0, 1, 255):
            with self.subTest(symbol=symbol):
                filler = run_trace(PHY, (feedback(Constant(symbol)), A, B), (4, 8), 8)
                self.assertEqual(timing(filler), timing(informative))
                self.assertEqual(available(filler), available(informative))
                self.assertEqual(filler.ledger, informative.ledger)
                strip = lambda trace: [(e.at_us, e.phase, e.event, e.frame_id, e.receiver) for e in trace.events]
                self.assertEqual(strip(filler), strip(informative))
                self.assertEqual([e.wire_symbol for e in filler.events if e.event == "start" and e.frame_id == "F"],
                                 [symbol])

    def test_feedback_reaches_each_addressed_inbox_with_its_start_as_source_time(self):
        loop, channel = run((feedback(Constant(3)), A, B), 2)
        for node in ("node_a", "node_b"):
            receipts = channel.view(node).receipts
            self.assertEqual([(r.received_us, r.notice.kind, r.notice.source_us, r.notice.symbol) for r in receipts],
                             [(2, NoticeKind.QUEUE_FEEDBACK, 0, 3)])
        self.assertEqual(channel.view("receiver_a").receipts, ())


class BoundaryTests(unittest.TestCase):
    def test_frames_ready_together_follow_submission_order(self):
        x, y = data("x", "a", "b", 0), data("y", "c", "d", 0)
        self.assertEqual(timing(run_trace(PHY, (x, y), (), 6)), {"x": (0, 0, 3, 3), "y": (0, 3, 6, 6)})
        self.assertEqual(timing(run_trace(PHY, (y, x), (), 6)), {"y": (0, 0, 3, 3), "x": (0, 3, 6, 6)})

    def test_opposite_directions_share_one_half_duplex_medium(self):
        forward = data("forward", "a", "b", 0)
        ack = Frame("ack", FrameKind.ACK, "b", ("a",), 1, 1, 0, Constant(1))
        reverse = data("reverse", "b", "a", 1)
        trace = run_trace(PHY, (forward, ack, reverse), (), 7)
        self.assertEqual(timing(trace), {"forward": (0, 0, 3, 3), "ack": (1, 3, 4, 4), "reverse": (1, 4, 7, 7)})
        self.assertEqual(accounts(trace.ledger), (6, 0, 0, 1, 0))

    def test_empty_queue_stays_idle_and_a_later_frame_starts_on_arrival(self):
        empty = run_trace(PHY, (), (3,), 5)
        self.assertEqual((empty.frames, empty.events, accounts(empty.ledger)), ((), (), (0, 0, 0, 0, 5)))
        self.assertEqual(empty.ticks[0].available, ())
        late = run_trace(PHY, (data("late", "a", "b", 4),), (), 9)
        self.assertEqual(timing(late), {"late": (4, 4, 7, 7)})
        self.assertEqual(accounts(late.ledger), (3, 0, 0, 0, 6))

    def test_service_time_rounds_partial_microseconds_up(self):
        self.assertEqual(Physical(8, 0).service_us(1, 2), 3)
        self.assertEqual(Physical(3, 0).service_us(1, 1), 6)
        self.assertEqual(Physical(3, 1).service_us(1, 1), 7)
        self.assertEqual(Physical(5, 0).service_us(0, 1), 2)
        self.assertEqual(Physical(8, 2).service_us(0, 0), 2)
        trace = run_trace(Physical(3, 0), (data("odd", "a", "b", 0, payload=1),), (5, 6), 6)
        self.assertEqual(timing(trace), {"odd": (0, 0, 6, 6)})
        self.assertEqual(available(trace), {5: {"b": ()}, 6: {"b": ("odd",)}})
        with self.assertRaisesRegex(ValueError, "positive time"):
            Physical(8, 0).service_us(0, 0)

    def test_delivery_one_microsecond_before_at_and_after_a_tick(self):
        for payload, end, on_time in ((2, 7, True), (3, 8, True), (4, 9, False)):
            with self.subTest(end=end):
                late_b = data("B", "node_b", "receiver_b", 2, payload=payload)
                trace = run_trace(PHY, (A, late_b), (8, 9), 9)
                self.assertEqual(timing(trace)["B"], (2, 4, end, end))
                ticks = available(trace)
                self.assertEqual(ticks[8]["receiver_b"], ("B",) if on_time else ())
                self.assertEqual(ticks[9]["receiver_b"], ("B",))

    def test_grant_and_ack_airtime_enters_the_ledger_and_delays_data(self):
        grant = Frame("G", FrameKind.GRANT, "arbiter", ("node_a",), 0, 1, 1, Constant(1))
        ack = Frame("K", FrameKind.ACK, "receiver_a", ("node_a",), 5, 1, 0, Constant(1))
        loop, channel = run((grant, A, ack), 8)
        self.assertEqual(timing(channel.records()), {"G": (0, 0, 2, 2), "A": (1, 2, 5, 5), "K": (5, 5, 6, 6)})
        self.assertEqual(accounts(channel.ledger(0, 8)), (3, 0, 2, 1, 2))
        self.assertEqual([(r.received_us, r.notice.kind, r.notice.source_us) for r in channel.view("node_a").receipts],
                         [(2, NoticeKind.GRANT, 0), (6, NoticeKind.ACK, 5)])
        self.assertEqual(channel.received("node_a"), ("G", "K"))
        self.assertEqual([d.frame_id for d in channel.deliveries("receiver_a")], ["A"])


class ObservationWindowTests(unittest.TestCase):
    def test_cut_at_six_counts_partial_service_and_resuming_matches_one_run(self):
        frames = (feedback(QueueBit()), A, B)
        loop, channel = run(frames, 6)
        self.assertEqual(accounts(channel.ledger(0, 6)), (4, 2, 0, 0, 0))
        self.assertEqual(timing(channel.records())["B"], (2, 5, None, None))
        self.assertEqual(channel.received("receiver_b"), ())
        loop.run(8)
        _, whole = run(frames, 8)
        self.assertEqual(channel.events, whole.events)
        self.assertEqual(channel.records(), whole.records())
        self.assertEqual(channel.ledger(0, 8), whole.ledger(0, 8))
        self.assertEqual(channel.ledger(0, 6), whole.ledger(0, 6))

    def test_every_window_balances_and_service_never_overlaps(self):
        frames = (feedback(QueueBit()), A, B,
                  Frame("K", FrameKind.ACK, "receiver_a", ("node_a",), 5, 1, 0, Constant(1)),
                  data("C", "node_c", "receiver_c", 11))
        _, channel = run(frames, 16)
        intervals = sorted((r.start_us, r.end_us) for r in channel.records())
        self.assertTrue(all(end <= start for (_, end), (start, _) in zip(intervals, intervals[1:])))
        for start in range(17):
            for end in range(start, 17):
                ledger = channel.ledger(start, end)
                parts = accounts(ledger)
                with self.subTest(window=(start, end)):
                    self.assertTrue(all(part >= 0 for part in parts))
                    self.assertEqual(sum(parts), end - start)
        with self.assertRaises(ValueError):
            channel.ledger(0, 17)


class ReplacementTests(unittest.TestCase):
    def _queued_behind_long_frame(self, long_until, replace_at):
        loop = EventLoop()
        channel = Channel(loop, PHY)
        channel.submit(data("long", "other", "sink", 0, payload=long_until - 1))
        channel.submit(data("x", "sensor", "follower", 1, payload=1, content="coarse"))
        channel.submit(data("y", "other", "sink", 2, payload=1))
        outcome = []
        loop.schedule(replace_at, Phase.SAMPLE, lambda: outcome.append(channel.replace("x", "precise")))
        loop.run(12)
        return channel, outcome

    def test_waiting_frame_takes_new_content_and_keeps_its_place(self):
        channel, outcome = self._queued_behind_long_frame(long_until=6, replace_at=3)
        self.assertEqual(outcome, [True])
        record = {r.frame.frame_id: r for r in channel.records()}["x"]
        self.assertEqual((record.frame.content, record.content, record.replacements),
                         ("coarse", "precise", ((3, "precise"),)))
        self.assertEqual(timing(channel.records()), {"long": (0, 0, 6, 6), "x": (1, 6, 8, 8), "y": (2, 8, 10, 10)})
        self.assertEqual([(d.frame_id, d.content) for d in channel.deliveries("follower")], [("x", "precise")])

    def test_publication_at_the_microsecond_the_channel_frees_precedes_dispatch(self):
        channel, outcome = self._queued_behind_long_frame(long_until=5, replace_at=5)
        self.assertEqual(outcome, [True])
        self.assertEqual(timing(channel.records())["x"], (1, 5, 7, 7))
        self.assertEqual(channel.deliveries("follower")[0].content, "precise")

    def test_started_payload_is_fixed_and_each_frame_is_sent_once(self):
        channel, outcome = self._queued_behind_long_frame(long_until=4, replace_at=5)
        self.assertEqual(outcome, [False])
        self.assertEqual(timing(channel.records())["x"], (1, 4, 6, 6))
        self.assertEqual([(d.frame_id, d.content) for d in channel.deliveries("follower")], [("x", "coarse")])
        self.assertEqual([e.event for e in channel.events if e.frame_id == "x"],
                         ["register", "start", "keep", "complete", "deliver"])

    def test_feedback_symbol_reads_the_requests_registered_when_it_starts(self):
        background = data("bg", "background", "sink", 0, payload=5)
        cases = (((feedback(QueueBit()), background), 1),
                 ((feedback(QueueBit()),), 0),
                 ((feedback(QueueBit()), data("bg", "background", "sink", 1, payload=5)), 0),
                 ((feedback(Constant(0)), background), 0))
        for frames, symbol in cases:
            with self.subTest(frames=[f.frame_id for f in frames], symbol=symbol):
                _, channel = run(frames, 2)
                self.assertEqual(channel.view("node_a").receipts[0].notice.symbol, symbol)
                self.assertEqual(timing(channel.records())["F"], (0, 0, 2, 2))


class PausedReplacementTests(unittest.TestCase):
    """A replacement records the phase that executed it, so it must run inside a loop callback."""

    def setUp(self):
        self.loop = EventLoop()
        self.channel = Channel(self.loop, PHY)
        self.channel.submit(data("first", "a", "b", 0, payload=5))
        self.channel.submit(data("waiting", "c", "d", 0, payload=1, content="coarse"))

    def assert_refused_without_change(self):
        before = (self.channel.events, self.channel.records())
        with self.assertRaisesRegex(RuntimeError, "not while the loop is paused"):
            self.channel.replace("waiting", "precise")
        self.assertEqual((self.channel.events, self.channel.records()), before)

    def finish(self):
        self.loop.run(8)
        self.assertTrue(all(isinstance(event.phase, Phase) for event in self.channel.events))
        return [(e.at_us, e.phase.name, e.event) for e in self.channel.events if e.frame_id == "waiting"]

    def test_pause_at_an_empty_microsecond_refuses_replacement(self):
        self.loop.run(2)
        self.assert_refused_without_change()
        self.assertEqual(self.finish(), [(0, "SAMPLE", "register"), (6, "DISPATCH", "start"),
                                         (8, "COMPLETE", "complete"), (8, "DELIVER", "deliver")])
        self.assertEqual(self.channel.deliveries("d")[0].content, "coarse")

    def test_pause_after_that_microsecond_ran_callbacks_refuses_replacement(self):
        self.loop.run(0)
        self.assertEqual([(e.phase, e.event) for e in self.channel.events][-1], (Phase.DISPATCH, "start"))
        self.assert_refused_without_change()
        self.assertEqual(self.finish()[-1], (8, "DELIVER", "deliver"))

    def test_scheduled_callbacks_replace_and_record_their_own_phase(self):
        self.loop.run(2)
        outcome = []
        self.loop.schedule(2, Phase.SAMPLE, lambda: outcome.append(self.channel.replace("waiting", "fine")))
        self.loop.schedule(3, Phase.DECIDE, lambda: outcome.append(self.channel.replace("waiting", "precise")))
        events = self.finish()
        self.assertEqual(outcome, [True, True])
        self.assertEqual(events[1:3], [(2, "SAMPLE", "replace"), (3, "DECIDE", "replace")])
        self.assertEqual([(d.frame_id, d.content) for d in self.channel.deliveries("d")], [("waiting", "precise")])


class WirePayloadTests(unittest.TestCase):
    """Decision 0004: receivers read only what the payload can carry."""

    def test_empty_payload_notices_arrive_and_pay_airtime_but_read_zero_whatever_the_preset(self):
        frames = tuple(Frame(f"n{i}", kind, "arbiter", ("node",), 0, 1, 0, Constant(7))
                       for i, kind in enumerate((FrameKind.ACK, FrameKind.GRANT, FrameKind.FEEDBACK)))
        loop, channel = run(frames, 4)
        self.assertEqual(timing(channel.records()), {"n0": (0, 0, 1, 1), "n1": (0, 1, 2, 2), "n2": (0, 2, 3, 3)})
        self.assertEqual(accounts(channel.ledger(0, 4)), (0, 1, 1, 1, 1))
        self.assertEqual([(r.received_us, r.notice.kind, r.notice.symbol) for r in channel.view("node").receipts],
                         [(1, NoticeKind.ACK, 0), (2, NoticeKind.GRANT, 0), (3, NoticeKind.QUEUE_FEEDBACK, 0)])
        self.assertEqual({(r.content, r.wire_symbol) for r in channel.records()}, {(Constant(7), 0)})
        self.assertEqual({e.wire_symbol for e in channel.events if e.event == "start"}, {0})

    def test_queued_empty_feedback_reads_zero_whichever_preset_replaces_it(self):
        def replaced_by(symbol):
            loop = EventLoop()
            channel = Channel(loop, PHY)
            channel.submit(data("head", "other", "sink", 0, payload=5))
            channel.submit(Frame("fb", FrameKind.FEEDBACK, "arbiter", ("sensor",), 0, 1, 0, Constant(0)))
            loop.schedule(2, Phase.SAMPLE, lambda: channel.replace("fb", Constant(symbol)))
            loop.run(8)
            return channel, {r.frame.frame_id: r for r in channel.records()}["fb"]

        (kept, kept_record), (changed, changed_record) = replaced_by(0), replaced_by(1)
        self.assertEqual(kept.view("sensor"), changed.view("sensor"))
        self.assertEqual([(r.received_us, r.notice.source_us, r.notice.symbol) for r in changed.view("sensor").receipts],
                         [(7, 6, 0)])
        self.assertEqual((kept_record.wire_symbol, changed_record.wire_symbol), (0, 0))
        self.assertEqual((changed_record.content, changed_record.replacements), (Constant(1), ((2, Constant(1)),)))
        wire = lambda channel: [(e.at_us, e.event, e.wire_symbol) for e in channel.events if e.frame_id == "fb"
                                and e.event != "replace"]
        self.assertEqual(wire(kept), wire(changed))

    def test_one_payload_byte_carries_255_but_not_256(self):
        def round_trip(payload, symbol):
            loop, channel = run((Frame("ack", FrameKind.ACK, "receiver", ("sender",), 0, 1, payload,
                                       Constant(symbol)),), 4)
            return [r.notice.symbol for r in channel.view("sender").receipts]

        self.assertEqual(round_trip(1, 255), [255])
        self.assertEqual(round_trip(2, 256), [256])
        with self.assertRaisesRegex(ValueError, "symbol 256 needs 9 bits, but 1 payload byte"):
            round_trip(1, 256)
        self.assertEqual((wire_symbol(255, 1), wire_symbol(256, 2), wire_symbol(256, 0)), (255, 256, 0))
        with self.assertRaises(ValueError):
            wire_symbol(256, 1)
        loop = EventLoop()
        channel = Channel(loop, PHY)
        channel.submit(data("head", "other", "sink", 0, payload=5))
        channel.submit(Frame("ack", FrameKind.ACK, "receiver", ("sender",), 0, 1, 1, Constant(0)))
        errors = []

        def widen(symbol):
            try:
                channel.replace("ack", Constant(symbol))
            except ValueError as error:
                errors.append(str(error))

        loop.schedule(2, Phase.SAMPLE, lambda: widen(256))
        loop.schedule(3, Phase.SAMPLE, lambda: widen(255))
        loop.run(10)
        self.assertEqual(len(errors), 1)
        self.assertRegex(errors[0], "symbol 256 needs 9 bits")
        self.assertEqual([r.notice.symbol for r in channel.view("sender").receipts], [255])
        self.assertEqual([at for at, _ in {r.frame.frame_id: r for r in channel.records()}["ack"].replacements], [3])

    def test_empty_data_frame_arrives_and_is_charged_but_hands_over_no_content(self):
        loop, channel = run((data("empty", "sensor", "follower", 0, payload=0, content="precise"),
                             data("full", "sensor", "follower", 1, payload=1, content="precise")), 4)
        self.assertEqual(timing(channel.records()), {"empty": (0, 0, 1, 1), "full": (1, 1, 3, 3)})
        self.assertEqual(accounts(channel.ledger(0, 4)), (3, 0, 0, 0, 1))
        self.assertEqual([(d.frame_id, d.delivered_us, d.content) for d in channel.deliveries("follower")],
                         [("empty", 1, None), ("full", 3, "precise")])
        self.assertEqual(channel.received("follower"), ("empty", "full"))
        records = {r.frame.frame_id: r for r in channel.records()}
        self.assertEqual((records["empty"].content, records["empty"].delivered_content), ("precise", None))
        self.assertEqual(records["full"].delivered_content, "precise")
        self.assertEqual(application_content(records["empty"].frame), None)


class PayloadCapacityTests(unittest.TestCase):
    """The dynamic queue bit needs a payload byte; a constant notice may have an empty payload."""

    def test_queue_bit_needs_a_payload_byte_but_a_constant_notice_may_be_empty(self):
        with self.assertRaisesRegex(ValueError, "needs a payload byte"):
            feedback(QueueBit(), payload=0)
        self.assertEqual(feedback(QueueBit(), payload=1).payload_bytes, 1)
        with self.assertRaisesRegex(ValueError, "needs a payload byte"):
            replace(feedback(QueueBit()), payload_bytes=0)
        for kind in (FrameKind.FEEDBACK, FrameKind.GRANT, FrameKind.ACK):
            with self.subTest(kind=kind):
                self.assertEqual(Frame("n", kind, "arbiter", ("node",), 0, 1, 0, Constant(7)).payload_bytes, 0)

    def test_empty_constant_feedback_is_delivered_and_pays_its_header_airtime(self):
        empty = feedback(Constant(0), payload=0)
        loop, channel = run((empty, A, B), 8)
        self.assertEqual(timing(channel.records()), {"F": (0, 0, 1, 1), "A": (1, 1, 4, 4), "B": (2, 4, 7, 7)})
        self.assertEqual(accounts(channel.ledger(0, 8)), (6, 1, 0, 0, 1))
        self.assertEqual([(r.received_us, r.notice.symbol) for r in channel.view("node_a").receipts], [(1, 0)])

    def test_submission_refuses_an_altered_frame_before_queueing_it(self):
        forged = feedback(QueueBit())
        object.__setattr__(forged, "payload_bytes", 0)
        loop = EventLoop()
        channel = Channel(loop, PHY)
        with self.assertRaisesRegex(ValueError, "needs a payload byte"):
            channel.submit(forged)
        loop.run(4)
        self.assertEqual((channel.records(), channel.events, channel.view("node_a").receipts), ((), (), ()))
        channel.submit(feedback(QueueBit(), ready=4))
        loop.run(6)
        self.assertEqual(timing(channel.records()), {"F": (4, 4, 6, 6)})

    def test_replacement_by_the_queue_bit_needs_payload_room_and_changes_nothing_otherwise(self):
        def queued_behind_background(payload):
            loop = EventLoop()
            channel = Channel(loop, PHY)
            channel.submit(data("bg", "background", "sink", 0, payload=5))
            channel.submit(feedback(Constant(0), payload=payload))
            outcome = []

            def swap():
                try:
                    outcome.append(channel.replace("F", QueueBit()))
                except ValueError as error:
                    outcome.append(str(error))

            loop.schedule(2, Phase.SAMPLE, swap)
            loop.run(10)
            return channel, outcome, {r.frame.frame_id: r for r in channel.records()}["F"]

        channel, outcome, record = queued_behind_background(payload=0)
        self.assertRegex(outcome[0], "needs a payload byte")
        self.assertEqual((record.content, record.replacements, record.wire_symbol), (Constant(0), (), 0))
        self.assertEqual((record.start_us, record.end_us), (6, 7))
        self.assertEqual([(e.event, e.receiver) for e in channel.events if e.frame_id == "F"],
                         [("register", None), ("start", None), ("complete", None), ("deliver", "node_a"),
                          ("deliver", "node_b")])
        channel, outcome, record = queued_behind_background(payload=1)
        self.assertEqual(outcome, [True])
        self.assertEqual((record.content, record.replacements, record.wire_symbol), (QueueBit(), ((2, QueueBit()),), 0))
        self.assertEqual((record.start_us, record.end_us), (6, 8))


class RegisteredQueueEncoder:
    """A feedback encoder that reads state outside the channel, as an arbiter's registry would be."""

    alphabet = 4
    largest = 3

    def __init__(self, registry):
        self.registry = registry

    def compose(self, waiting):
        return min(len(self.registry), 3)


class ExchangeTests(unittest.TestCase):
    """Request frames, message payloads and arbiter encoders used by the multi-vehicle study."""

    def test_requests_reach_the_arbiter_and_pay_airtime_in_their_own_account(self):
        request = Frame("R", FrameKind.REQUEST, "node_a", ("arbiter",), 0, 1, 1, Constant(13))
        loop, channel = run((request, A), 6)
        self.assertEqual(timing(channel.records()), {"R": (0, 0, 2, 2), "A": (1, 2, 5, 5)})
        ledger = channel.ledger(0, 6)
        self.assertEqual((ledger.request_us, ledger.data_us, ledger.idle_us), (2, 3, 1))
        self.assertEqual(ledger.busy_us(FrameKind.REQUEST), 2)
        self.assertEqual([(r.received_us, r.notice.kind, r.notice.symbol) for r in channel.view("arbiter").receipts],
                         [(2, NoticeKind.REQUEST, 13)])
        self.assertEqual(channel.record("R").wire_symbol, 13)
        with self.assertRaisesRegex(ValueError, "not submitted"):
            channel.record("missing")
        with self.assertRaises(ValueError):
            Frame("R", FrameKind.REQUEST, "node_a", ("arbiter",), 0, 1, 1, RegisteredQueueEncoder([]))

    def test_data_frames_carry_message_bytes_that_fit_their_payload(self):
        message = bytes(range(11))
        padded = data("D", "node_a", "receiver_a", 0, payload=13, content=message)
        loop, channel = run((padded,), 14)
        self.assertEqual(timing(channel.records()), {"D": (0, 0, 14, 14)})
        self.assertEqual([(d.frame_id, d.content) for d in channel.deliveries("receiver_a")], [("D", message)])
        self.assertEqual(channel.record("D").delivered_content, message)
        for payload, content in ((10, message), (13, b"")):
            with self.subTest(payload=payload, content=content), self.assertRaises(ValueError):
                data("D", "node_a", "receiver_a", 0, payload=payload, content=content)

    def test_feedback_may_compose_from_an_external_registry_within_its_declared_symbols(self):
        registry = []
        encoder = RegisteredQueueEncoder(registry)
        loop = EventLoop()
        channel = Channel(loop, PHY)
        channel.submit(Frame("F1", FrameKind.FEEDBACK, "arbiter", ("node",), 0, 1, 1, encoder))
        channel.submit(Frame("F2", FrameKind.FEEDBACK, "arbiter", ("node",), 3, 1, 1, encoder))
        loop.schedule(1, Phase.SAMPLE, lambda: registry.extend(["x", "y"]))
        loop.run(6)
        self.assertEqual([r.notice.symbol for r in channel.view("node").receipts], [0, 2])
        with self.assertRaisesRegex(ValueError, "needs a payload byte"):
            Frame("F", FrameKind.FEEDBACK, "arbiter", ("node",), 0, 1, 0, encoder)

        class Liar(RegisteredQueueEncoder):
            def compose(self, waiting):
                return 4

        loop = EventLoop()
        channel = Channel(loop, PHY)
        channel.submit(Frame("F", FrameKind.FEEDBACK, "arbiter", ("node",), 0, 1, 1, Liar(registry)))
        with self.assertRaisesRegex(ValueError, "outside its declared symbols"):
            loop.run(2)


class ObserverTests(unittest.TestCase):
    def test_observers_see_each_event_as_it_executes_and_may_react_to_deliveries(self):
        loop = EventLoop()
        channel = Channel(loop, PHY)
        seen, queued = [], []

        def react(event):
            seen.append((event.at_us, event.phase.name, event.event, event.frame_id))
            if event.event == "deliver" and event.frame_id == "A":
                queued.append((channel.waiting(), channel.in_service()))
                channel.submit(data("reply", "receiver_a", "node_a", loop.now_us, payload=1))

        channel.observe(react)
        channel.submit(A)
        channel.submit(B)
        loop.run(12)
        self.assertEqual(seen[:3], [(1, "SAMPLE", "register", "A"), (1, "DISPATCH", "start", "A"),
                                    (2, "SAMPLE", "register", "B")])
        self.assertIn((4, "SAMPLE", "register", "reply"), seen)
        # When A was delivered, B waited and nothing was on the air.
        self.assertEqual([[f.frame_id for f in waiting] for waiting, _ in queued], [["B"]])
        self.assertEqual([busy for _, busy in queued], [None])
        self.assertEqual(timing(channel.records())["reply"], (4, 7, 9, 9))
        with self.assertRaises(TypeError):
            channel.observe("not callable")


class ValidationTests(unittest.TestCase):
    def test_rejects_invalid_physical_parameters(self):
        for rate, overhead in ((0, 0), (-8, 0), (True, 0), (8.0, 0), (8, -1), (8, 0.5)):
            with self.subTest(rate=rate, overhead=overhead), self.assertRaises(ValueError):
                Physical(rate, overhead)
        for header, payload in ((-1, 2), (1, 2.0), (False, 1)):
            with self.subTest(header=header, payload=payload), self.assertRaises(ValueError):
                PHY.service_us(header, payload)

    def test_rejects_malformed_frames(self):
        good = dict(frame_id="f", kind=FrameKind.DATA, source="a", receivers=("b",), ready_us=0,
                    header_bytes=1, payload_bytes=1)
        Frame(**good)
        for change in ({"frame_id": ""}, {"kind": "data"}, {"receivers": ["b"]}, {"receivers": ()},
                       {"receivers": ("b", "b")}, {"receivers": ("a",)}, {"ready_us": -1},
                       {"header_bytes": 1.0}, {"content": 7}, {"kind": FrameKind.GRANT},
                       {"kind": FrameKind.ACK, "content": QueueBit()}, {"kind": FrameKind.FEEDBACK, "content": "x"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Frame(**{**good, **change})
        with self.assertRaises(ValueError):
            Constant(-1)

    def test_channel_rejects_duplicates_empty_frames_past_submissions_and_unknown_replacements(self):
        loop = EventLoop()
        channel = Channel(loop, PHY)
        channel.submit(A)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            channel.submit(A)
        with self.assertRaisesRegex(ValueError, "positive time"):
            channel.submit(data("empty", "a", "b", 3, payload=0, header=0))
        errors = []

        def attempt(frame_id, content):
            try:
                channel.replace(frame_id, content)
            except ValueError as error:
                errors.append(str(error))

        loop.schedule(0, Phase.SAMPLE, lambda: attempt("A", "precise"))
        loop.schedule(2, Phase.SAMPLE, lambda: attempt("A", 5))
        loop.schedule(2, Phase.SAMPLE, lambda: attempt("missing", "precise"))
        loop.run(2)
        self.assertEqual(len(errors), 3)
        self.assertRegex(errors[0], "not registered")
        self.assertRegex(errors[1], "data content")
        self.assertRegex(errors[2], "not registered")
        self.assertEqual([e.event for e in channel.events], ["register", "start"])
        with self.assertRaises(ValueError):
            channel.submit(data("past", "a", "b", 1))
        with self.assertRaises(ValueError):
            run_trace(PHY, (A,), (8, 4), 8)
        with self.assertRaises(ValueError):
            run_trace(PHY, (A,), (4, 9), 8)


if __name__ == "__main__":
    unittest.main()
