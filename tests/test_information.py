import unittest
from dataclasses import FrozenInstanceError

from autonomy_lab.information import Inbox, Notice, NoticeKind
from autonomy_lab.kernel import EventLoop, Phase


class InformationBoundaryTests(unittest.TestCase):
    def test_delayed_feedback_cannot_change_prior_decision_view(self):
        def observe(hidden_workload):
            loop = EventLoop()
            sender, neighbor = Inbox("sender"), Inbox("neighbor")
            views = []
            loop.schedule(1, Phase.DELIVER, lambda: neighbor.deliver(
                Notice(NoticeKind.GRANT, 0, hidden_workload), loop.now_us))
            loop.schedule(1, Phase.DELIVER, lambda: sender.deliver(
                Notice(NoticeKind.ACK, 0, 7), loop.now_us))
            loop.schedule(4, Phase.DELIVER, lambda: sender.deliver(
                Notice(NoticeKind.QUEUE_FEEDBACK, 1, hidden_workload), loop.now_us))
            for t in (1, 3, 4):
                loop.schedule(t, Phase.DECIDE, lambda: views.append(sender.snapshot(loop.now_us)))
            loop.run(4)
            return views

        light, heavy = observe(0), observe(1)
        self.assertEqual(light[:2], heavy[:2])
        self.assertEqual(light[1].receipts[0].notice.kind, NoticeKind.ACK)
        self.assertNotEqual(light[2], heavy[2])
        self.assertEqual(heavy[2].receipts[-1].notice.source_us, 1)

    def test_out_of_order_source_times_keep_arrival_order(self):
        inbox = Inbox("a")
        inbox.deliver(Notice(NoticeKind.GRANT, 2, 1), 3)
        first = inbox.snapshot(3)
        inbox.deliver(Notice(NoticeKind.ACK, 0, 2), 4)
        self.assertEqual(first, inbox.snapshot(3))
        self.assertEqual([r.notice.source_us for r in inbox.snapshot(4).receipts], [2, 0])
        with self.assertRaises(FrozenInstanceError):
            first.now_us = 100

    def test_impossible_protocol_events_are_rejected(self):
        inbox = Inbox("a")
        with self.assertRaises(ValueError):
            inbox.deliver(Notice(NoticeKind.ACK, 3, 0), 2)
        inbox.deliver(Notice(NoticeKind.GRANT, 0, 0), 4)
        with self.assertRaises(ValueError):
            inbox.deliver(Notice(NoticeKind.ACK, 1, 0), 3)
        with self.assertRaises(ValueError):
            Notice(NoticeKind.ACK, 0, True)
