import unittest

from autonomy_lab.kernel import EventLoop, Phase


class EventLoopTests(unittest.TestCase):
    def test_phase_and_fifo_tie_break(self):
        loop = EventLoop()
        trace = []
        for phase in reversed(Phase):
            for index in (0, 1):
                loop.schedule(10, phase, lambda p=phase, i=index: trace.append((loop.now_us, p, i)))
        loop.run(10)
        self.assertEqual(trace, [(10, p, i) for p in Phase for i in (0, 1)])

    def test_horizon_is_inclusive_and_resumption_preserves_same_tick_phase(self):
        loop = EventLoop()
        trace = []
        loop.schedule(6, Phase.DELIVER, lambda: trace.append(6))
        loop.schedule(4, Phase.CONTROL, lambda: trace.append(4))
        loop.run(3)
        self.assertEqual((loop.now_us, trace), (3, []))
        loop.run(4)
        self.assertEqual(trace, [4])
        with self.assertRaises(ValueError):
            loop.schedule(4, Phase.SAMPLE, lambda: None)
        loop.run(7)
        self.assertEqual((loop.now_us, trace), (7, [4, 6]))

    def test_phase_names_only_the_callback_being_executed(self):
        loop = EventLoop()
        seen = []
        self.assertIsNone(loop.phase)
        for phase in (Phase.CONTROL, Phase.DELIVER):
            loop.schedule(2, phase, lambda: seen.append((loop.now_us, loop.phase)))
        loop.run(2)
        self.assertEqual(seen, [(2, Phase.DELIVER), (2, Phase.CONTROL)])
        # Paused at a microsecond whose callbacks already ran: nothing is executing.
        self.assertIsNone(loop.phase)
        with self.assertRaises(ValueError):
            loop.schedule(2, Phase.SAMPLE, lambda: None)
        loop.schedule(2, Phase.DISPATCH, lambda: seen.append((loop.now_us, loop.phase)))
        loop.run(3)
        self.assertEqual(seen[-1], (2, Phase.DISPATCH))
        self.assertIsNone(loop.phase)

    def test_generated_event_joins_end_of_current_phase(self):
        loop = EventLoop()
        trace = []

        def first():
            trace.append("first")
            loop.schedule(0, Phase.DECIDE, lambda: trace.append("generated"))

        loop.schedule(0, Phase.DECIDE, first)
        loop.schedule(0, Phase.DECIDE, lambda: trace.append("second"))
        loop.run(0)
        self.assertEqual(trace, ["first", "second", "generated"])

    def test_rejects_past_and_invalid_time(self):
        loop = EventLoop()
        loop.run(5)
        for invalid in (4, -1, 5.5, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                loop.schedule(invalid, Phase.DELIVER, lambda: None)
        with self.assertRaises(ValueError):
            loop.run(0)
        with self.assertRaises(TypeError):
            loop.schedule(6, 1, lambda: None)

    def test_nested_execution_fails_and_invalidates_partial_run(self):
        loop = EventLoop()
        loop.schedule(0, Phase.DECIDE, lambda: loop.run(1))
        with self.assertRaisesRegex(RuntimeError, "nested"):
            loop.run(1)
        with self.assertRaisesRegex(RuntimeError, "invalidated"):
            loop.run(2)
