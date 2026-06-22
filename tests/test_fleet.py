import json
import random
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest import mock

from autonomy_lab import fleet as f
from autonomy_lab import vision
from autonomy_lab.calibration import ServiceProfile
from autonomy_lab.channel import Constant, Frame, FrameKind, Physical
from autonomy_lab.enumeration import Action
from autonomy_lab.kernel import EventLoop, Phase


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ServiceProfile(json.loads((ROOT / "studies" / "study_001" / "calibration" / "profile.json").read_text(
    encoding="utf-8")))
SMALL = f.FleetConfig(groups=2, ticks=80, warmup_ticks=10)
PHY = Physical(1, 40)


def method(name, feedback="silent", progressive=False, **policy):
    kind = policy.pop("kind", "fixed")
    thresholds = policy.pop("thresholds_us", ())
    return f.Method(name, progressive, feedback, f.Policy(kind, **policy), thresholds_us=thresholds,
                    oracle=kind == "oracle")


PRECISE = method("precise", low=Action.PRECISE)
PROGRESSIVE = method("progressive", progressive=True, low=Action.PROGRESSIVE)
QUANTIZED = method("quantized", "quantized", kind="quantized", threshold=2, thresholds_us=(500, 2000, 6000))
FILLER = method("filler", "uninformative", low=Action.PRECISE)


class TrackerTests(unittest.TestCase):
    def tracker(self):
        return f.Tracker(0, 0.0, 500.0, 1.0, 100.0, 1e5, 300_000, 5.0)

    def measurements(self):
        draw = random.Random(3).random
        return [(t, 500.0 * t / 1e6 + 0.3 * (draw() - 0.5), 0.01, t) for t in range(5_000, 200_000, 10_000)]

    def test_out_of_order_arrivals_fuse_where_they_were_sampled(self):
        ordered, shuffled = self.tracker(), self.tracker()
        items = self.measurements()
        for item in items:
            ordered.add(*item)
        for item in random.Random(9).sample(items, len(items)):
            shuffled.add(*item)
        self.assertEqual(ordered.estimate(200_000), shuffled.estimate(200_000))
        self.assertAlmostEqual(ordered.estimate(200_000)[0], 100.0, delta=0.5)

    def test_frames_fuse_once_refinements_supersede_and_late_arrivals_drop(self):
        tracker = self.tracker()
        self.assertEqual(tracker.add(10_000, 5.0, 1.0, "frame"), "fused")
        self.assertEqual(tracker.add(10_000, 5.2, 1.0, "frame"), "duplicate")
        self.assertEqual(tracker.add(10_000, 5.1, 0.01, "frame", supersede=True), "superseded")
        self.assertEqual(tracker.pending[0][2:4], (5.1, 0.01))
        tracker.estimate(400_000)
        # The measurement left the window, so the anchor moved to its sample time.
        self.assertEqual((tracker.pending, tracker.anchor[0]), ([], 10_000))
        self.assertEqual(tracker.add(5_000, 2.5, 0.01, "older than the anchor"), "late")
        self.assertEqual(tracker.add(50_000, 25.0, 0.01, "after the anchor"), "fused")
        self.assertEqual((tracker.counts["fused"], tracker.counts["duplicate"], tracker.counts["late"]), (2, 1, 1))

    def test_the_innovation_gate_ignores_a_gross_outlier(self):
        clean, spoiled = self.tracker(), self.tracker()
        for item in self.measurements():
            clean.add(*item)
            spoiled.add(*item)
        spoiled.add(105_000, 80.0, 0.01, "outlier")
        self.assertEqual(clean.estimate(200_000), spoiled.estimate(200_000))
        spoiled.estimate(500_000)
        self.assertEqual(spoiled.counts["gated"], 1)


class ControlTests(unittest.TestCase):
    def test_lqr_gains_stabilise_the_sampled_double_integrator(self):
        dt = 0.01
        kp, kv = f.lqr_gains(dt, 1 / 100, 1 / 400, 1 / 250_000)
        self.assertGreater(kp, 0)
        self.assertGreater(kv, 0)
        # Closed loop A - B K; a 2x2 matrix is Schur stable iff |det| < 1 and |trace| < 1 + det.
        m11, m12 = 1 - dt * dt / 2 * kp, dt - dt * dt / 2 * kv
        m21, m22 = -dt * kp, 1 - dt * kv
        det, trace = m11 * m22 - m12 * m21, m11 + m22
        self.assertLess(abs(det), 1)
        self.assertLess(abs(trace), 1 + det)


class ScenarioTests(unittest.TestCase):
    def test_scenarios_replay_and_namespaces_never_share_draws(self):
        a = f.make_scenario(SMALL, "calibration", "poisson", 0)
        self.assertEqual(a, f.make_scenario(SMALL, "calibration", "poisson", 0))
        b = f.make_scenario(SMALL, "heldout", "poisson", 0)
        self.assertNotEqual(a.disturbance, b.disturbance)
        self.assertNotEqual(a.background, b.background)
        self.assertNotEqual(a.frame_u(0, 3), b.frame_u(0, 3))
        self.assertNotEqual(a.image_seed(1, 3), b.image_seed(1, 3))

    def test_background_load_and_structure_follow_the_traffic_kind(self):
        long = replace(SMALL, ticks=2000)
        horizon = long.ticks * long.period_us

        def load(kind):
            scenario = f.make_scenario(replace(long, traffic=f.Traffic(kind, 0.35)), "test", kind, 1)
            return scenario, sum(f.transaction_airtime(long, b) for _, b, _ in scenario.background) / horizon

        for kind in ("poisson", "periodic", "bursty"):
            with self.subTest(kind=kind):
                self.assertAlmostEqual(load(kind)[1], 0.35, delta=0.07)
        periodic, _ = load("periodic")
        times = [t for t, _, station in periodic.background if station == "bg0"]
        self.assertEqual(len({b - a for a, b in zip(times, times[1:])} - {0}) <= 2, True)

        def dispersion(scenario):
            counts = [0] * (horizon // 50_000)
            for t, _, _ in scenario.background:
                counts[t // 50_000] += 1
            mean = sum(counts) / len(counts)
            return sum((c - mean) ** 2 for c in counts) / len(counts) / mean

        self.assertGreater(dispersion(load("bursty")[0]), 2 * dispersion(load("poisson")[0]))
        none = f.make_scenario(replace(SMALL, traffic=f.Traffic("none", 0.0)), "test", "none", 0)
        self.assertEqual(none.background, ())


class EncoderAndPolicyTests(unittest.TestCase):
    def frames(self):
        request = Frame("r", FrameKind.REQUEST, "a", ("arbiter",), 0, 10, 1, Constant(13))
        grant = Frame("g", FrameKind.GRANT, "arbiter", ("a",), 0, 10, 0, Constant(0))
        data = Frame("d", FrameKind.DATA, "a", ("b",), 0, 10, 200)
        return request, grant, data

    def test_the_arbiter_counts_only_registered_airtime(self):
        request, grant, data = self.frames()
        self.assertEqual(f.registered_backlog((request, grant, data), PHY), 120 + 1720)
        quantizer = f.RemainingQuantizer((500, 1000, 2000), PHY)
        self.assertEqual((quantizer.alphabet, quantizer.largest), (4, 3))
        self.assertEqual([quantizer.compose(w) for w in ((), (request,), (grant,), (grant, data))], [0, 0, 0, 2])
        with self.assertRaises(ValueError):
            f.RemainingQuantizer((2000, 500), PHY)

    def test_the_task_coder_recommends_precise_only_when_the_backlog_covers_its_extra_time(self):
        loop = EventLoop()
        times = {"fast": 30, "refine": 200, "precise": 800}
        coder = f.TaskCoder(loop, 1_000, times, 100, True, PHY)
        request, grant, data = self.frames()
        # Fast would be ready at 1030; the backlog of 1840 us would still hold it back by 810 us.
        self.assertEqual(coder.compose((grant, data)), 1)
        self.assertEqual(f.TaskCoder(loop, 1_000, times, 0, True, PHY).compose((grant, data)), 2)
        self.assertEqual(f.TaskCoder(loop, 1_000, times, 0, False, PHY).compose(()), 0)

    def test_policies_read_only_their_own_signal_and_respect_the_action_set(self):
        view = f.LocalView(0, False, (100, 3000, 3000), (2, 0, 0), 0, 4000)
        dark = replace(view, dark=True)
        self.assertIs(f.Policy("history", threshold=1000).decide(dark, False), Action.PRECISE)
        self.assertIs(f.Policy("history", threshold=2000).decide(view, False), Action.PRECISE)
        self.assertIs(f.Policy("history", threshold=2500, alpha=0.5).decide(view, False), Action.FAST)
        self.assertIs(f.Policy("quantized", threshold=3).decide(view, False), Action.FAST)
        self.assertIs(f.Policy("quantized", threshold=2).decide(view, False), Action.PRECISE)
        self.assertIs(f.Policy("coder", low=Action.PROGRESSIVE).decide(replace(view, feedback=(1, 0, 0)), True),
                      Action.PROGRESSIVE)
        self.assertIs(f.Policy("coder").decide(replace(view, feedback=(1, 0, 0)), False), Action.FAST)
        self.assertIs(f.Policy("oracle", threshold=5000, low=Action.PROGRESSIVE).decide(view, True), Action.PROGRESSIVE)
        with self.assertRaises(ValueError):
            f.Method("leak", False, "silent", f.Policy("oracle"))


class EpisodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = f.make_scenario(SMALL, "test", "poisson", 0)
        cls.results = {m.name: f.run_episode(SMALL, cls.scenario, m, PROFILE, trace=True)
                       for m in (PRECISE, PROGRESSIVE, QUANTIZED, FILLER)}

    def test_an_episode_replays_identically(self):
        again = f.run_episode(SMALL, self.scenario, PRECISE, PROFILE, trace=True)
        first = self.results["precise"]
        self.assertEqual((again.cost, again.counts, again.ledger, again.metrics),
                         (first.cost, first.counts, first.ledger, first.metrics))
        self.assertEqual(again.trace, first.trace)

    def test_channel_and_cpu_accounts_balance_over_the_window(self):
        for name, result in self.results.items():
            ledger = result.ledger
            window = ledger["window_us"][1] - ledger["window_us"][0]
            with self.subTest(arm=name):
                self.assertEqual(sum(ledger[k] for k in ("data", "feedback", "grant", "ack", "request", "idle")), window)
                self.assertTrue(all(ledger[k] >= 0 for k in ("data", "feedback", "grant", "ack", "request", "idle")))
                self.assertLessEqual(ledger["sensing_data"], ledger["data"])
                self.assertTrue(all(0 < busy < window for busy in ledger["cpu_busy"]))
        self.assertEqual(self.results["precise"].ledger["feedback"], 0)
        self.assertEqual(self.results["quantized"].ledger["feedback"], self.results["filler"].ledger["feedback"])
        self.assertGreater(self.results["filler"].ledger["feedback"], 0)

    def test_every_transaction_runs_request_grant_data_ack_back_to_back(self):
        for name, result in self.results.items():
            done = [t for t in result.trace["transactions"] if t["ack_us"] is not None]
            self.assertGreater(len(done), 100)
            for t in done:
                with self.subTest(arm=name, transaction=t["id"]):
                    self.assertLessEqual(t["request_ready_us"], t["request_start_us"])
                    self.assertLess(t["request_start_us"], t["grant_us"])
                    # The grant ends where the data starts: nothing can slip between them.
                    self.assertEqual(t["grant_us"], t["data_start_us"])
                    self.assertLess(t["data_start_us"], t["data_end_us"])
                    self.assertLess(t["data_end_us"], t["ack_us"])

    def test_each_frame_is_sent_at_most_once_and_fused_once(self):
        for name, result in self.results.items():
            counts = result.counts
            sent = {}
            for t in result.trace["transactions"]:
                if t["station"].startswith("leader") and t["data_end_us"] is not None:
                    sent.setdefault(t["station"], []).append(t["id"])
            frames = [row for row in result.trace["rows"] if "frame" in row]
            delivered = [row for row in frames if row["delivered"] is not None]
            with self.subTest(arm=name):
                self.assertEqual(counts["measurements_duplicate"], 0)
                self.assertEqual(counts["measurements_fused"], len(delivered))
                self.assertEqual(len(delivered), sum(len(ids) for ids in sent.values()))
                self.assertEqual(counts["frames"], len(frames))
                self.assertLessEqual(len(delivered), counts["frames"])
        progressive = self.results["progressive"].counts
        self.assertGreater(progressive["refine_replaced"] + progressive["refine_dropped"], 0)

    def test_the_cost_recomputes_from_the_per_tick_trace(self):
        for name, result in self.results.items():
            ticks = [r for r in result.trace["rows"] if "tick" in r and r["tick"] >= SMALL.warmup_ticks]
            stage = [(r["e_p"] / SMALL.tol_position_mm) ** 2 + (r["e_v"] / SMALL.tol_speed_mm_s) ** 2
                     + (r["u"] / SMALL.control_ref_mm_s2) ** 2 for r in ticks]
            with self.subTest(arm=name):
                self.assertAlmostEqual(result.cost, sum(stage) / len(stage), places=9)
                self.assertEqual(len(ticks), SMALL.groups * (SMALL.ticks - SMALL.warmup_ticks))

    def test_hidden_queue_state_cannot_change_a_decision_made_on_the_same_history(self):
        config = replace(SMALL, ticks=20, warmup_ticks=2, traffic=f.Traffic("none", 0.0))
        quiet = f.make_scenario(config, "test", "counterexample", 0)
        # A background request registered just before leader 0 samples frame 5: hidden from its history.
        moment = config.sample_us(0, 5) - 300
        busy = replace(quiet, background=((moment, 300, "bg0"),))

        def frame(result, number):
            return next(r for r in result.trace["rows"] if r.get("frame") == number and r["group"] == 0)

        history = method("history", kind="history", threshold=1500)
        for arm in (history, method("fixed", low=Action.FAST)):
            a = frame(f.run_episode(config, quiet, arm, PROFILE, trace=True), 5)
            b = frame(f.run_episode(config, busy, arm, PROFILE, trace=True), 5)
            with self.subTest(arm=arm.name):
                self.assertEqual(a["view"], b["view"])
                self.assertEqual(a["action"], b["action"])
        oracle = method("oracle", kind="oracle", threshold=500)
        a = frame(f.run_episode(config, quiet, oracle, PROFILE, trace=True), 5)
        b = frame(f.run_episode(config, busy, oracle, PROFILE, trace=True), 5)
        self.assertNotEqual(a["view"]["queue_us"], b["view"]["queue_us"])
        self.assertEqual((a["action"], b["action"]), ("fast", "precise"))

    def test_image_fidelity_runs_the_estimators_on_frames_rendered_where_the_leader_is(self):
        config = replace(SMALL, groups=1, ticks=12, warmup_ticks=2)
        scenario = f.make_scenario(config, "test", "image", 0)
        image = f.run_episode(config, scenario, PRECISE, PROFILE, fidelity="image", trace=True)
        replayed = f.run_episode(config, scenario, PRECISE, PROFILE, trace=True)
        self.assertEqual(image.counts["frames"], 12)
        image_errors = [r["errors_mm"]["precise"] for r in image.trace["rows"] if "frame" in r]
        replay_errors = [r["errors_mm"]["precise"] for r in replayed.trace["rows"] if "frame" in r]
        self.assertNotEqual(image_errors, replay_errors)
        self.assertLess(max(abs(e) for e in image_errors if e is not None), 0.5)
        with self.assertRaises(ValueError):
            f.run_episode(config, scenario, PRECISE, PROFILE, fidelity="wall-clock")


class CpuTests(unittest.TestCase):
    def test_the_backlog_counts_the_running_job_once(self):
        loop, seen = EventLoop(), {}
        cpu = f.Cpu(loop)
        loop.schedule(0, Phase.SAMPLE, lambda: cpu.submit(5_000, lambda: None))
        loop.schedule(1_000, Phase.SAMPLE, lambda: cpu.submit(3_000, lambda: None))
        for at in (0, 1_000, 6_000, 9_000):
            loop.schedule(at, Phase.DECIDE, lambda at=at: seen.setdefault(at, cpu.backlog_us()))
        loop.run(10_000)
        # 5 ms of work at 0; at 1 ms, 4 ms left of it and 3 ms behind; at 6 ms, 2 ms of the second job.
        self.assertEqual(seen, {0: 5_000, 1_000: 7_000, 6_000: 2_000, 9_000: 0})


if __name__ == "__main__":
    unittest.main()
