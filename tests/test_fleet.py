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


def on_air(result):
    """(leader, source frame) -> its data frames that went on the air, identified from the received bytes."""
    sent = {}
    for frame in result.trace["frames"]:
        if frame["kind"] == "data" and frame["source"].startswith("leader") and frame["start_us"] is not None:
            sent.setdefault((frame["source"], frame["source_frame"]), []).append(frame)
    return sent


class ScriptedPolicy(f.Policy):
    """Precise at some ticks, progressive at others, fast otherwise; dark frames stay precise."""

    PRECISE_TICKS, PROGRESSIVE_TICKS = (), ()

    def decide(self, view, progressive):
        tick = view.now_us // 10_000
        if view.dark or tick in self.PRECISE_TICKS:
            return Action.PRECISE
        return Action.PROGRESSIVE if tick in self.PROGRESSIVE_TICKS else Action.FAST


class Reorder(ScriptedPolicy):
    # At cpu_scale 15.2, frame 2's long precise job delays frame 3's fast job past frame 4's decision, so
    # frame 4 runs before frame 3's refinement, which then arrives after a newer frame's result.
    PRECISE_TICKS, PROGRESSIVE_TICKS = (2, 4, 5), (3,)


REORDER = f.Method("reorder", True, "silent", Reorder("fixed"))
TASK = f.Method("r1_task", True, "task", f.Policy("coder", low=Action.PROGRESSIVE), margin_us=-10 ** 9)


def reorder_run(background=()):
    config = replace(SMALL, groups=1, ticks=7, warmup_ticks=1, cpu_scale=15.2, traffic=f.Traffic("none", 0.0))
    scenario = replace(f.make_scenario(config, "test", "reorder", 0), background=background)
    return f.run_episode(config, scenario, REORDER, PROFILE, trace=True)


def boundaries(result):
    """Where each refinement met its frame: still waiting, on the air, acknowledged, or behind a newer frame."""
    sent = on_air(result)
    transactions = {t["id"]: t for t in result.trace["transactions"]}
    first = {}
    for row in result.trace["rows"]:
        if "frame" in row and row["published"]:
            first[(f"leader{row['group']}", row["frame"])] = row["published"][0][0]
    cases = Counter()
    for row in result.trace["rows"]:
        if "frame" not in row or len(row["published"]) < 2:
            continue
        key, refined = (f"leader{row['group']}", row["frame"]), row["published"][1][0]
        if any(k[0] == key[0] and k[1] > key[1] and at < refined for k, at in first.items()):
            cases["behind a newer frame"] += 1
        if not sent.get(key):
            continue
        frame = sent[key][0]
        t = transactions[int(frame["id"][1:].split(".")[0])]
        if frame["path"] == "refine":
            cases["waiting"] += 1
        elif t["ack_us"] is not None and refined >= t["ack_us"]:
            cases["acknowledged"] += 1
        elif refined >= t["data_start_us"]:
            cases["on the air"] += 1
    return cases


class SingleSendTests(unittest.TestCase):
    """A frame goes on the air at most once and never after a newer one, judged by the source frame
    that the received bytes decode to, not by transaction identifiers."""

    def assertSentOnce(self, result):
        sent = on_air(result)
        self.assertTrue(sent)
        self.assertEqual({key: len(frames) for key, frames in sent.items() if len(frames) > 1}, {})
        self.assertEqual(result.counts["measurements_duplicate"], 0)
        for station in {station for station, _ in sent}:
            ordered = sorted((frames[0]["start_us"], frame) for (s, frame), frames in sent.items() if s == station)
            self.assertEqual([frame for _, frame in ordered], sorted(frame for _, frame in ordered))
            # Resources: one request, grant, data and acknowledgement per source frame on the air, apart
            # from a request still waiting when the episode ends.
            requests = [fr for fr in result.trace["frames"] if fr["kind"] == "request" and fr["source"] == station]
            self.assertIn(len(requests) - len(ordered), (0, 1))
            # What the follower received names its source frame and sample time.
            delivered = [fr for (s, _), frames in sent.items() if s == station for fr in frames if fr["received"]]
            self.assertTrue(delivered)
            self.assertTrue(all(fr["source_frame"] is not None and fr["source_sample_us"] is not None
                                for fr in delivered))

    def test_the_reviewed_refinement_after_the_acknowledgement_stays_local(self):
        # Review of 4b8ad62: slow_cpu, r1_task, held-out episode 3. Group 1's coarse result of frame 0
        # was acknowledged at 6314 us; its refinement, ready at 6752 us, then went on the air again.
        config = replace(f.FleetConfig(ticks=5, warmup_ticks=1), cpu_scale=8.0)
        result = f.run_episode(config, f.make_scenario(config, "heldout", "slow_cpu", 3), TASK, PROFILE, trace=True)
        self.assertSentOnce(result)
        row = next(r for r in result.trace["rows"] if r.get("frame") == 0 and r["group"] == 1)
        self.assertEqual(row["published"], [(5232, "fast"), (6752, "refine")])
        carried = on_air(result)[("leader1", 0)]
        self.assertEqual([(fr["path"], fr["delivered_us"], fr["source_sample_us"]) for fr in carried],
                         [("fast", 6194, 5000)])
        ack = next(t["ack_us"] for t in result.trace["transactions"] if t["id"] == int(carried[0]["id"][1:-5]))
        self.assertLess(ack, 6752)
        self.assertGreaterEqual(result.counts["refine_dropped"], 1)

    def test_every_boundary_keeps_one_send_per_source_frame(self):
        runs = [
            (replace(SMALL, ticks=60, warmup_ticks=5), "poisson"),
            (replace(SMALL, ticks=60, warmup_ticks=5, cpu_scale=8.0), "slow"),
        ]
        cases = Counter()
        for config, name in runs:
            result = f.run_episode(config, f.make_scenario(config, "test", name, 0), PROGRESSIVE, PROFILE, trace=True)
            self.assertSentOnce(result)
            cases.update(boundaries(result))
        for background in ((), ((56_900, 300, "bg0"), (56_950, 300, "bg1"))):
            result = reorder_run(background)
            self.assertSentOnce(result)
            cases.update(boundaries(result))
        self.assertTrue(all(cases[name] > 0 for name in ("waiting", "on the air", "acknowledged",
                                                          "behind a newer frame")), cases)

    def test_an_older_refinement_never_displaces_a_newer_frame_waiting_for_the_channel(self):
        # Two background transactions keep the channel busy, so frame 4's precise result is still waiting
        # for its data slot when frame 3's refinement arrives at 61983 us.
        result = reorder_run(((56_900, 300, "bg0"), (56_950, 300, "bg1")))
        self.assertSentOnce(result)
        rows = {r["frame"]: r for r in result.trace["rows"] if "frame" in r}
        self.assertEqual(rows[3]["published"][1], (61983, "refine"))
        self.assertLess(rows[4]["published"][0][0], 61983)
        sent = on_air(result)
        self.assertEqual([fr["path"] for fr in sent[("leader0", 3)]], ["fast"])
        self.assertEqual([fr["path"] for fr in sent[("leader0", 4)]], ["precise"])
        self.assertGreater(sent[("leader0", 4)][0]["start_us"], 61983)


class RequestCodeTests(unittest.TestCase):
    """The arbiter learns a data length only from the one-byte code its request carried."""

    def test_the_public_code_is_exact_for_the_study_and_refuses_what_it_cannot_carry(self):
        code = f.FleetConfig().length_code()
        self.assertEqual(code.lengths, (13,) + tuple(range(100, 301)))
        self.assertEqual({code.decode(code.encode(n)) for n in code.lengths}, set(code.lengths))
        self.assertEqual(len({code.encode(n) for n in code.lengths}), len(code.lengths))
        with self.assertRaisesRegex(ValueError, "no code"):
            code.encode(99)
        with self.assertRaisesRegex(ValueError, "do not fit"):
            f.FleetConfig(traffic=f.Traffic("poisson", 0.35, payload_min=1, payload_max=400))
        wide = f.FleetConfig(request_bytes=2, traffic=f.Traffic("poisson", 0.35, payload_min=1, payload_max=400))
        self.assertEqual(len(wide.length_code().lengths), 400)
        # A coarse result serialises to 11 bytes; leaders reserve the 13-byte slot of the largest message.
        self.assertEqual((vision.message_bytes("fast"), vision.message_bytes("precise"), f.SENSING_SLOT_BYTES),
                         (11, 13, 13))

    def reviewed(self, length, encode=None):
        config = replace(f.FleetConfig(ticks=5, warmup_ticks=1, feedback_lead_us=1566), traffic=f.Traffic("none", 0.0))
        quantized = method("quantized", "quantized", kind="quantized", threshold=0, thresholds_us=(2500,))
        scenario = replace(f.make_scenario(config, "review-diagnostic", "wire", 0), background=((0, length, "bg0"),))
        with mock.patch.object(f.LengthCode, "encode", encode or f.LengthCode.encode):
            trace = f.run_episode(config, scenario, quantized, PROFILE, trace=True).trace
        request = next(fr for fr in trace["frames"] if fr["source"] == "bg0" and fr["kind"] == "request")
        data = next(fr for fr in trace["frames"] if fr["source"] == "bg0" and fr["kind"] == "data")
        feedback = [fr["wire_symbol"] for fr in sorted(trace["frames"], key=lambda fr: fr["id"]) if fr["kind"] == "feedback"]
        return config.length_code(), request, data, feedback

    def test_different_lengths_travel_as_different_codes_and_the_arbiter_decodes_them(self):
        # Review of 4b8ad62: 255 and 300 bytes both went out as symbol 255, yet the feedback in
        # [128, 256) us said 0 and 1, because the arbiter read the exact length from the transaction.
        code, short_request, short_data, short_feedback = self.reviewed(255)
        _, long_request, long_data, long_feedback = self.reviewed(300)
        self.assertNotEqual(short_request["wire_symbol"], long_request["wire_symbol"])
        self.assertEqual((code.decode(short_request["wire_symbol"]), code.decode(long_request["wire_symbol"])), (255, 300))
        self.assertEqual((short_data["payload_bytes"], long_data["payload_bytes"]), (255, 300))
        self.assertEqual((short_feedback[0], long_feedback[0]), (0, 1))

    def test_the_same_delivered_requests_give_the_same_arbiter_information(self):
        # A sender that holds 300 bytes but asks for 255 gets exactly what an honest 255-byte request gets.
        honest = self.reviewed(255)
        original = f.LengthCode.encode
        claims = self.reviewed(300, lambda code, n: original(code, 255 if n == 300 else n))
        self.assertEqual(claims[1]["wire_symbol"], honest[1]["wire_symbol"])
        self.assertEqual(claims[2]["payload_bytes"], 255)
        self.assertEqual(claims[3], honest[3])

    def test_the_arbiter_never_reads_the_senders_own_length(self):
        class Sealed(f._Transaction):
            def __getattribute__(self, name):
                if name == "payload":
                    raise AssertionError("the arbiter read a length that no request carried")
                return super().__getattribute__(name)

        scenario = f.make_scenario(SMALL, "test", "sealed", 0)
        with mock.patch.object(f, "_Transaction", Sealed):
            sealed = f.run_episode(SMALL, scenario, QUANTIZED, PROFILE)
        traced = f.run_episode(SMALL, scenario, QUANTIZED, PROFILE, trace=True)
        self.assertEqual(sealed.cost, traced.cost)
        code = SMALL.length_code()
        requests = {fr["id"][:-4]: fr for fr in traced.trace["frames"] if fr["kind"] == "request"}
        data = {fr["id"][:-5]: fr for fr in traced.trace["frames"] if fr["kind"] == "data"}
        registered = [t for t in traced.trace["transactions"] if t["reserved"] is not None]
        self.assertGreater(len(registered), 50)
        for t in registered:
            request = requests[f"t{t['id']}"]
            with self.subTest(transaction=t["id"]):
                self.assertEqual(t["reserved"], code.decode(request["wire_symbol"]))
                self.assertEqual(data[f"t{t['id']}"]["payload_bytes"], t["reserved"])
                expected = f.SENSING_SLOT_BYTES if t["station"].startswith("leader") else t["payload"]
                self.assertEqual(t["reserved"], expected)


if __name__ == "__main__":
    unittest.main()
