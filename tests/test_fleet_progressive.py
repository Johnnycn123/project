"""STUDY-003's closed-loop extensions: the ladder profile's codec, the grant boundary of a refinement, the free
feedback diagnostic, action tables and the evaluation-only diagnostics."""

import json
import unittest
from dataclasses import replace
from pathlib import Path

from autonomy_lab import fleet as f
from autonomy_lab import ladder as lad
from autonomy_lab import ladder_profile as lp
from autonomy_lab import vision
from autonomy_lab.calibration import Service, ServiceProfile
from autonomy_lab.enumeration import Action

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ServiceProfile(json.loads((ROOT / "studies" / "study_001" / "calibration" / "profile.json").read_text(
    encoding="utf-8")))
LADDER = lp.LadderProfile(json.loads((ROOT / "studies" / "study_003" / "sensing" / "profile.json").read_text(
    encoding="utf-8")))
LIT = (("normal", 1.0),)


class FixedProfile:
    """One lit bin whose every frame takes the given service times and errors, sent with the uniform codec."""

    codec = lad.UniformCodec()

    def __init__(self, coarse_us: int, refine_us: int, precise_us: int, errors=(0.25, 0.01, 0.005)) -> None:
        self.times = {"fast": coarse_us, "refine": refine_us, "precise": precise_us}
        self.errors = dict(zip(("fast", "refine", "precise"), errors))
        self.bins = {"lit": vision.Conditions(130.0, 0.6, 4.0, 2.0)}

    def bin_for(self, conditions):
        return "lit"

    def draw(self, bin_name, u):
        return Service(0, bin_name, dict(self.times), {p: True for p in vision.PATHS}, dict(self.errors),
                       {p: 13 for p in vision.PATHS})

    def error_variance(self, path, bin_name=None, floor_mm=0.01):
        return max(self.errors[path] ** 2, floor_mm ** 2)

    def bin_index(self, bin_name):
        return 0

    def bin_name(self, index):
        return "lit"

    def median_service_us(self, path):
        return self.times[path]


def method(name, feedback="silent", progressive=False, thresholds=(), **policy):
    kind = policy.pop("kind", "fixed")
    return f.Method(name, progressive, feedback, f.Policy(kind, **policy), thresholds_us=thresholds)


QUIET = f.FleetConfig(groups=1, ticks=40, warmup_ticks=5, light_mix=LIT, traffic=f.Traffic("none", 0.0))
PROGRESSIVE = method("progressive", progressive=True, low=Action.PROGRESSIVE)


class GrantBoundaryTests(unittest.TestCase):
    """On an idle channel a request goes on the air at the coarse result, takes 128 us, and the grant 120 us:
    the data frame starts 248 us after the coarse result. A refinement published in that microsecond's SAMPLE
    phase still replaces the waiting content; one microsecond later the coarse result is already on the air."""

    def run_with(self, refine_us):
        scenario = f.make_scenario(QUIET, "test/boundary", "quiet", 0)
        return f.run_episode(QUIET, scenario, PROGRESSIVE, FixedProfile(40, refine_us, 700), trace=True,
                             diagnose=True)

    def test_a_refinement_ready_at_the_data_start_is_sent(self):
        result = self.run_with(248)
        counts = result.diagnostics["counts"]
        charged = counts["frames|progressive"]
        self.assertEqual(counts["progressive|refined_sent"], charged)
        self.assertEqual(counts["sent|progressive|refine"], charged)
        frames = [r for r in result.trace["frames"] if r["kind"] == "data"]
        self.assertTrue(frames and all(r["path"] == "refine" for r in frames))
        self.assertEqual(result.counts["refine_dropped"], 0)

    def test_a_refinement_one_microsecond_late_stays_local(self):
        result = self.run_with(249)
        counts = result.diagnostics["counts"]
        charged = counts["frames|progressive"]
        self.assertEqual(counts["progressive|coarse_sent_refine_later"], charged)
        self.assertEqual(result.counts["refine_dropped"], result.counts["frames"])
        frames = [r for r in result.trace["frames"] if r["kind"] == "data"]
        self.assertTrue(frames and all(r["path"] == "fast" for r in frames))
        # The discarded refinements still occupied the processor.
        self.assertEqual(result.diagnostics["cpu"]["refine_off_air_us"], 249 * charged)
        self.assertEqual(result.diagnostics["cpu"]["busy_us|progressive|refine"], 249 * charged)

    def test_raw_diagnostics_keep_every_wait_and_refinement(self):
        scenario = f.make_scenario(QUIET, "test/boundary", "quiet", 0)
        result = f.run_episode(QUIET, scenario, PROGRESSIVE, FixedProfile(40, 120, 700), diagnose="raw")
        charged = result.diagnostics["counts"]["frames|progressive"]
        self.assertEqual(result.diagnostics["raw"]["waits_us"]["progressive"], [248] * charged)
        self.assertEqual(result.diagnostics["raw"]["refine_us"], [120] * charged)
        self.assertNotIn("raw", self.run_with(100).diagnostics)
        with self.assertRaises(ValueError):
            f.run_episode(QUIET, scenario, PROGRESSIVE, FixedProfile(40, 120, 700), diagnose="all")

    def test_the_wait_from_the_coarse_result_to_the_data_start_is_the_handshake(self):
        result = self.run_with(100)
        # 248 us on an idle channel: the second wait bucket [250, 500) stays empty, the first holds everything.
        self.assertEqual(result.diagnostics["waits_us"]["progressive"][0], result.diagnostics["counts"]["frames|progressive"])
        self.assertEqual(result.diagnostics["counts"]["wait_sum_us|progressive"],
                         248 * result.diagnostics["counts"]["frames|progressive"])


class CodecTests(unittest.TestCase):
    def test_the_ladder_profile_sends_every_result_in_13_bytes_at_1_256_mm(self):
        config = replace(QUIET, groups=2)
        scenario = f.make_scenario(config, "test/codec", "quiet", 0)
        result = f.run_episode(config, scenario, PROGRESSIVE, LADDER, trace=True)
        data = [r for r in result.trace["frames"] if r["kind"] == "data" and r["source"].startswith("leader")]
        self.assertTrue(data)
        for record in data:
            self.assertEqual(record["payload_bytes"], 13)
        airtimes = {r["end_us"] - r["start_us"] for r in data if r["end_us"] is not None}
        self.assertEqual(airtimes, {40 + 8 * (10 + 13)})
        paths = {r["path"] for r in data}
        self.assertLessEqual(paths, {"fast", "refine", "precise"})

    def test_legacy_runs_are_unchanged_by_the_diagnostics(self):
        config = replace(QUIET, groups=2, traffic=f.Traffic("poisson", 0.35))
        scenario = f.make_scenario(config, "test/legacy", "poisson", 1)
        for arm in (PROGRESSIVE, method("precise", low=Action.PRECISE)):
            plain = f.run_episode(config, scenario, arm, LEGACY)
            diagnosed = f.run_episode(config, scenario, arm, LEGACY, diagnose=True)
            with self.subTest(arm=arm.name):
                self.assertEqual((plain.cost, plain.counts, plain.ledger, plain.metrics),
                                 (diagnosed.cost, diagnosed.counts, diagnosed.ledger, diagnosed.metrics))
                self.assertIsNone(plain.diagnostics)


class FeedbackArmTests(unittest.TestCase):
    config = f.FleetConfig(groups=3, ticks=60, warmup_ticks=10, traffic=f.Traffic("poisson", 0.35))

    @classmethod
    def setUpClass(cls):
        cls.scenario = f.make_scenario(cls.config, "test/feedback", "poisson", 2)

    def test_an_empty_broadcast_costs_what_the_quantized_one_costs_when_no_one_reads_it(self):
        fixed = {"low": Action.PROGRESSIVE}
        null = f.run_episode(self.config, self.scenario, method("null", "uninformative", True, **fixed), LADDER)
        paid = f.run_episode(self.config, self.scenario, method("paid", "quantized", True, (500, 2000), **fixed),
                             LADDER)
        silent = f.run_episode(self.config, self.scenario, method("silent", "silent", True, **fixed), LADDER)
        self.assertEqual((null.cost, null.ledger, null.counts), (paid.cost, paid.ledger, paid.counts))
        self.assertGreater(null.ledger["feedback"], 0)
        self.assertEqual(silent.ledger["feedback"], 0)
        window = null.ledger["window_us"][1] - null.ledger["window_us"][0]
        for result in (null, silent):
            self.assertEqual(sum(result.ledger[k] for k in ("data", "feedback", "grant", "ack", "request", "idle")),
                             window)

    def test_free_symbols_cost_no_airtime_and_arrive_at_the_opportunity(self):
        arm = method("free", "free", True, (500, 2000), low=Action.PROGRESSIVE)
        result = f.run_episode(self.config, self.scenario, arm, LADDER, record=True)
        self.assertEqual(result.ledger["feedback"], 0)
        seen = [d for d in result.decisions if not d["skipped"] and d["view"]["feedback"] is not None]
        self.assertTrue(seen)
        for d in seen:
            symbol, start, arrival = d["view"]["feedback"]
            self.assertEqual((start, arrival), (d["sample_us"] - self.config.feedback_lead_us,) * 2)
            self.assertIn(symbol, (0, 1, 2))
        self.assertGreater(len({d["view"]["feedback"][0] for d in seen}), 1)
        with self.assertRaises(ValueError):
            method("bad", "free", True, (500, 2000), kind="oracle", threshold=1.0)

    def test_a_symbol_table_acts_on_the_free_symbol_and_never_on_the_hidden_queue_without_it(self):
        cuts = (("smoothed_delay_us", (700.0,)),)
        keys = tuple((f"g{g}|smoothed_delay_us:{c}|symbol:{s}", "precise" if s else "fast")
                     for g in range(3) for c in range(2) for s in range(3))
        table = f.Policy("action_table", high=Action.PROGRESSIVE, split="symbol", history_cuts=cuts, actions=keys)
        free = f.run_episode(self.config, self.scenario, f.Method("free", True, "free", table, (500, 2000)), LADDER,
                             record=True)
        silent = f.run_episode(self.config, self.scenario, f.Method("silent", True, "silent", table), LADDER,
                               record=True)
        actions = lambda result: [d["action"] for d in result.decisions if not d["skipped"] and not d["dark"]]
        # Without a symbol the key reads symbol 0: the silent run takes the fast path at every lit frame.
        self.assertEqual(set(actions(silent)), {"fast"})
        self.assertEqual(set(actions(free)), {"fast", "precise"})
        # The diagnostics count exactly the lit decisions the symbol turned from fast to precise.
        diagnosed = f.run_episode(self.config, self.scenario, f.Method("free", True, "free", table, (500, 2000)),
                                  LADDER, diagnose=True)
        charged = [d for d in free.decisions if not d["skipped"] and not d["dark"]
                   and d["tick"] >= self.config.warmup_ticks]
        changed = sum(d["action"] == "precise" for d in charged)
        self.assertEqual(diagnosed.diagnostics["counts"].get("message_changed|precise", 0), changed)
        self.assertNotIn("message_changed|fast", diagnosed.diagnostics["counts"])


class ConstantSymbolTests(unittest.TestCase):
    """Decision 0006's diagnostic M: the quantized broadcast unchanged on the air, the constant 0 delivered."""

    config = f.FleetConfig(groups=3, ticks=60, warmup_ticks=10, traffic=f.Traffic("poisson", 0.35), cpu_scale=2.0)
    cuts = (("smoothed_delay_us", (700.0,)),)

    @classmethod
    def setUpClass(cls):
        cls.scenario = f.make_scenario(cls.config, "test/constant", "poisson", 3)

    def run_arm(self, feedback, policy, **options):
        method = f.Method(feedback, True, feedback, policy, (1308, 2434) if feedback != "uninformative" else ())
        return f.run_episode(self.config, self.scenario, method, LADDER, **options)

    @staticmethod
    def outcome(result):
        return (result.cost, result.group_costs, result.metrics, result.counts, result.ledger)

    def test_a_rule_that_ignores_the_symbol_runs_identically_with_real_and_constant_symbols(self):
        history = f.Policy("action_table", high=Action.PRECISE, history_cuts=self.cuts,
                           actions=(("g1|smoothed_delay_us:1", "progressive"),))
        for policy in (f.Policy("fixed", low=Action.PRECISE), history):
            quantized, constant = self.run_arm("quantized", policy), self.run_arm("constant", policy)
            null = self.run_arm("uninformative", policy)
            with self.subTest(policy=policy.kind):
                self.assertEqual(self.outcome(constant), self.outcome(quantized))
                self.assertEqual(self.outcome(constant), self.outcome(null))
                self.assertGreater(constant.ledger["feedback"], 0)

    def test_a_symbol_rule_sees_only_the_constant_while_the_air_carries_the_real_symbol(self):
        keys = tuple((f"g{g}|smoothed_delay_us:{c}|symbol:{s}", "fast" if s else "precise")
                     for g in range(3) for c in range(2) for s in range(3))
        table = f.Policy("action_table", high=Action.PRECISE, split="symbol", history_cuts=self.cuts, actions=keys)
        quantized = self.run_arm("quantized", table, record=True, trace=True)
        constant = self.run_arm("constant", table, record=True, trace=True)
        null = self.run_arm("uninformative", table)
        # Same airtime and the constant 0 for every delivered broadcast: the constant arm is the null arm.
        self.assertEqual(self.outcome(constant), self.outcome(null))
        self.assertEqual(constant.ledger["feedback"], quantized.ledger["feedback"])
        lit = lambda result: [d for d in result.decisions if not d["skipped"] and not d["dark"]]
        self.assertTrue(all(d["view"]["feedback"] is None or d["view"]["feedback"][0] == 0 for d in lit(constant)))
        self.assertTrue(any(d["view"]["feedback"] and d["view"]["feedback"][0] > 0 for d in lit(quantized)))
        self.assertEqual({d["action"] for d in lit(constant)}, {"precise"})
        self.assertIn("fast", {d["action"] for d in lit(quantized)})
        # The arbiter still composed the real symbols on the air in the constant arm.
        symbols = {r["wire_symbol"] for r in constant.trace["frames"] if r["kind"] == "feedback"}
        self.assertGreater(len(symbols - {None}), 1)
        # Receipt keeps its time: a delivered constant differs from no broadcast at all.
        first = next(d for d in lit(constant) if d["view"]["feedback"] is not None)
        self.assertLess(first["view"]["feedback"][2], first["sample_us"])


class ActionTableTests(unittest.TestCase):
    def test_keys_map_to_any_action_and_tables_are_validated(self):
        cuts = (("last_delay_us", (300.0,)),)
        table = f.Policy("action_table", high=Action.PRECISE, history_cuts=cuts,
                         actions=(("g0|last_delay_us:0", "progressive"), ("g1|last_delay_us:1", "fast")))
        view = lambda group, delay: f.LocalView(0, False, (delay,), None, 0, group=group)
        self.assertEqual(table.decide(view(0, 248), True), Action.PROGRESSIVE)
        self.assertEqual(table.decide(view(0, 248), False), Action.FAST)
        self.assertEqual(table.decide(view(1, 900), True), Action.FAST)
        self.assertEqual(table.decide(view(1, 248), True), Action.PRECISE)
        self.assertEqual(table.decide(f.LocalView(0, True, (248,), None, 0), True), Action.PRECISE)
        described = table.describe()
        self.assertEqual(described["actions"], [["g0|last_delay_us:0", "progressive"], ["g1|last_delay_us:1", "fast"]])
        for bad in ({"actions": (("k", "slow"),)}, {"actions": (("k", "fast"), ("k", "precise"))},
                    {"fast_keys": ("k",)}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                f.Policy("action_table", history_cuts=cuts, **bad)
        with self.assertRaises(ValueError):
            f.Policy("history_table", history_cuts=cuts, actions=(("k", "fast"),))
        with self.assertRaises(ValueError):
            f.Policy("action_table", actions=(("k", "fast"),))

    def test_hidden_queue_state_cannot_change_an_action_table_decision(self):
        config = replace(QUIET, ticks=20, warmup_ticks=2, groups=2)
        quiet = f.make_scenario(config, "test", "isolation", 0)
        moment = config.sample_us(0, 5) - 300
        busy = replace(quiet, background=((moment, 300, "bg0"),))
        cuts = (("smoothed_delay_us", (300.0,)), ("since_ack_us", (3000.0,)))
        table = f.Policy("action_table", high=Action.PRECISE, history_cuts=cuts,
                         actions=(("g0|smoothed_delay_us:0|since_ack_us:1", "progressive"),))
        arm = f.Method("table", True, "silent", table)

        def frame(result, number):
            return next(r for r in result.trace["rows"] if r.get("frame") == number and r["group"] == 0)

        a = frame(f.run_episode(config, quiet, arm, LADDER, trace=True), 5)
        b = frame(f.run_episode(config, busy, arm, LADDER, trace=True), 5)
        self.assertEqual((a["view"], a["action"]), (b["view"], b["action"]))


class DiagnosticsTests(unittest.TestCase):
    def test_every_charged_frame_is_counted_once_by_what_happened_to_it(self):
        config = f.FleetConfig(groups=3, ticks=80, warmup_ticks=10, traffic=f.Traffic("poisson", 0.65), cpu_scale=4.0)
        scenario = f.make_scenario(config, "test/diagnostics", "busy", 0)
        result = f.run_episode(config, scenario, PROGRESSIVE, LADDER, diagnose=True)
        counts = result.diagnostics["counts"]
        frames = sum(v for k, v in counts.items() if k.startswith("frames|"))
        self.assertEqual(frames, config.groups * (config.ticks - config.warmup_ticks))
        for action in ("progressive", "precise"):
            decided = counts.get(f"frames|{action}", 0)
            sent = sum(v for k, v in counts.items() if k.startswith(f"sent|{action}|"))
            self.assertEqual(sent, decided)
        lit = counts["frames|progressive"] - counts.get("dark|progressive", 0)
        outcomes = sum(v for k, v in counts.items() if k.startswith("progressive|"))
        self.assertEqual(outcomes, lit)
        self.assertGreater(counts.get("progressive|coarse_sent_refine_later", 0), 0)
        self.assertGreater(counts.get("progressive|refined_sent", 0), 0)
        cpu = result.diagnostics["cpu"]
        self.assertLessEqual(cpu["refine_off_air_us"], cpu["busy_us|progressive|refine"])
        self.assertEqual(sum(result.diagnostics["waits_us"]["progressive"]),
                         sum(v for k, v in counts.items() if k.startswith("sent|progressive|") and not k.endswith("none")))


class SendOnceTests(unittest.TestCase):
    def test_every_source_frame_goes_on_the_air_once_and_fuses_once_with_refinement(self):
        config = f.FleetConfig(groups=3, ticks=120, warmup_ticks=10, traffic=f.Traffic("poisson", 0.35), cpu_scale=2.0)
        scenario = f.make_scenario(config, "test/once", "poisson", 4)
        for arm in (PROGRESSIVE, method("quantized", "quantized", True, (1308, 2434), low=Action.PROGRESSIVE)):
            result = f.run_episode(config, scenario, arm, LADDER, trace=True)
            with self.subTest(arm=arm.name):
                data = [r for r in result.trace["frames"] if r["kind"] == "data" and r["source"].startswith("leader")
                        and r["start_us"] is not None]
                sources = [(r["source"], r["source_frame"]) for r in data]
                self.assertEqual(len(sources), len(set(sources)))
                self.assertEqual(result.counts["measurements_duplicate"], 0)
                delivered = [r for r in data if r["received"]]
                self.assertEqual(result.counts["measurements_fused"] + result.counts["measurements_late"],
                                 len(delivered))
                # Each group's frames go on the air in sampling order: never an older frame after a newer one.
                for group in range(config.groups):
                    order = [r["source_frame"] for r in sorted(data, key=lambda r: r["start_us"])
                             if r["source"] == f"leader{group}"]
                    self.assertEqual(order, sorted(order))
                ledger = result.ledger
                window = ledger["window_us"][1] - ledger["window_us"][0]
                self.assertEqual(sum(ledger[k] for k in ("data", "feedback", "grant", "ack", "request", "idle")),
                                 window)
                self.assertTrue(all(0 < busy < window for busy in ledger["cpu_busy"]))


if __name__ == "__main__":
    unittest.main()
