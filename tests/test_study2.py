"""STUDY-002 stages: the deployed rules read the strata the analysis uses, and the analysis entry recovers known
truth from episode records and stops on records that do not form the frozen design."""

import copy
import json
import random
import unittest
from pathlib import Path

from autonomy_lab import conditional as c
from autonomy_lab import conditional_stats as cs
from autonomy_lab import fleet as f
from autonomy_lab import study2
from autonomy_lab.calibration import ServiceProfile
from autonomy_lab.study import digest, method_from_dict

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ServiceProfile(json.loads((ROOT / "studies" / "study_001" / "calibration" / "profile.json").read_text(
    encoding="utf-8")))
SLOW = f.FleetConfig(groups=3, ticks=60, warmup_ticks=10, cpu_scale=8.0)
SILENT = f.Method("silent", False, "silent", f.Policy("history", threshold=0))


class TableRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = f.make_scenario(SLOW, "test", "table", 0)
        cls.base = f.run_episode(SLOW, cls.scenario, SILENT, PROFILE, record=True)

    def key(self, decision):
        return "|".join(c.stratum(decision, study2.DESIGN["spec"]))

    def test_a_deployed_table_takes_the_fast_path_exactly_at_its_strata(self):
        keys = {}
        for d in self.base.decisions:
            if not d["skipped"] and not d["dark"]:
                keys[self.key(d)] = keys.get(self.key(d), 0) + 1
        fast = sorted(keys, key=lambda k: (-keys[k], k))[:2]
        method = method_from_dict(study2.family_method("t", study2.FAMILIES["silent"], fast, study2.DESIGN))
        run = f.run_episode(SLOW, self.scenario, method, PROFILE, record=True)
        decided = [d for d in run.decisions if not d["skipped"]]
        self.assertGreater(sum(d["action"] == "fast" for d in decided), 0)
        for d in decided:
            with self.subTest(group=d["group"], tick=d["tick"]):
                expected = "fast" if not d["dark"] and self.key(d) in fast else "precise"
                self.assertEqual(d["action"], expected)

    def test_an_empty_table_is_the_always_precise_baseline(self):
        for name in ("silent", "free_q"):
            method = method_from_dict(study2.family_method("t", study2.FAMILIES[name], [], study2.DESIGN))
            run = f.run_episode(SLOW, self.scenario, method, PROFILE)
            self.assertEqual(run.cost, self.base.cost)
        self.assertEqual(study2.rule_signature(study2.family_method("a", study2.FAMILIES["uninformative"], [],
                                                                    study2.DESIGN)),
                         study2.rule_signature(study2.family_method("b", study2.FAMILIES["quantized"], [],
                                                                    study2.DESIGN)))

    def test_the_methods_round_trip_and_only_the_reference_reads_the_queue(self):
        for name, family in study2.FAMILIES.items():
            described = study2.family_method(name, family, ["g0|dim|smoothed_delay_us:0"], study2.DESIGN)
            self.assertEqual(method_from_dict(described).describe(), described)
        with self.assertRaisesRegex(ValueError, "true queue"):
            f.Method("x", False, "silent", f.Policy("table", split="queue"))
        with self.assertRaisesRegex(ValueError, "only a table"):
            f.Policy("history", fast_keys=("a",))


HISTORY_CUTS = (("smoothed_delay_us", (700.0,)), ("last_delay_us", (300.0,)), ("outstanding", (1.0,)),
                ("since_ack_us", (3000.0,)))


class InformationContractTests(unittest.TestCase):
    """Decision 0005: under the routing contract a leader knows whether its image is dark, not the simulated
    light level; a rule that reads the light level is an augmented-information rule."""

    def view(self, light, **changes):
        fields = dict(now_us=50_000, dark=False, grant_delays_us=(248,) * 8, feedback=None, cpu_backlog_us=0,
                      group=0, light=light, last_grant_us=48_000, last_ack_us=48_400)
        fields.update(changes)
        return f.LocalView(**fields)

    def test_a_frozen_table_reads_the_light_level_beyond_the_routing_contract(self):
        # The review's check: only the light level changes, and the frozen table changes its action.
        table = f.Policy("table", fast_keys=("g0|dim|smoothed_delay_us:0",), cuts_us=(700.0,))
        self.assertEqual((table.decide(self.view("dim"), False), table.decide(self.view("bright"), False)),
                         (f.Action.FAST, f.Action.PRECISE))
        self.assertTrue(table.reads_light)
        history = f.Policy("history_table", fast_keys=("g0|smoothed_delay_us:0|last_delay_us:0|outstanding:0|"
                                                       "since_ack_us:0",), history_cuts=HISTORY_CUTS)
        self.assertFalse(history.reads_light)
        self.assertEqual({history.decide(self.view(light), False) for light in ("dim", "normal", "bright")},
                         {f.Action.FAST})
        self.assertEqual(history.decide(self.view("dim", dark=True), False), f.Action.PRECISE)
        with self.assertRaisesRegex(ValueError, "legal history feature"):
            f.Policy("history_table", history_cuts=(("queue_us", (1.0,)),))
        with self.assertRaisesRegex(ValueError, "own cut points"):
            f.Policy("history_table", cuts_us=(700.0,), history_cuts=HISTORY_CUTS)

    def test_a_history_rule_tells_apart_two_delivered_histories_of_one_coarse_stratum(self):
        # Two decisions of one recorded episode in the same coarse stratum (group and smoothed grant delay
        # class, what a stratum table may read without the light level) whose delivered histories differ. A
        # history rule going fast at the later one's key, which no earlier decision has, leaves the episode
        # unchanged up to it: the earlier decision keeps its view and stays precise, the later one goes fast.
        scenario = f.make_scenario(SLOW, "test", "history-rule", 0)
        base = f.run_episode(SLOW, scenario, SILENT, PROFILE, record=True)
        probe = f.Policy("history_table", history_cuts=HISTORY_CUTS)
        eligible = [d for d in base.decisions if not d["skipped"] and not d["dark"]]
        coarse = lambda d: (d["group"], c.features(d)["smoothed_delay_us"] >= 700)
        key = lambda d: probe.table_key(c.local_view(d))
        first_of = {}
        for d in eligible:
            first_of.setdefault(key(d), d)
        pair = next((a, b) for b in first_of.values() for a in eligible
                    if a["sample_us"] < b["sample_us"] and coarse(a) == coarse(b) and key(a) != key(b))
        earlier, later = pair
        self.assertNotEqual((earlier["view"], earlier["history"]["digest"]), (later["view"], later["history"]["digest"]))
        rule = f.Method("history", False, "silent", f.Policy("history_table", fast_keys=(key(later),),
                                                              history_cuts=HISTORY_CUTS))
        run = f.run_episode(SLOW, scenario, rule, PROFILE, record=True)
        seen = {(d["group"], d["tick"]): d for d in run.decisions}
        self.assertEqual(seen[(earlier["group"], earlier["tick"])]["view"], earlier["view"])
        self.assertEqual((seen[(earlier["group"], earlier["tick"])]["action"],
                          seen[(later["group"], later["tick"])]["action"]), ("precise", "fast"))
        # The method round-trips through its description, so a frozen protocol can hold it.
        self.assertEqual(method_from_dict(rule.describe()).describe(), rule.describe())


# --- the analysis entry on generated records with known truth ----------------------------------------

TRUTH = {("bright", "low"): 2.0, ("bright", "high"): -2.0, ("normal", "low"): 1.0, ("normal", "high"): 1.0,
         ("dim", "low"): 1.0, ("dim", "high"): -1.0}
COUNTS = {("bright", "low"): 20, ("bright", "high"): 5, ("normal", "low"): 20, ("normal", "high"): 5,
          ("dim", "low"): 10}


def protocol(episodes=80):
    return {"design": {"window": 10, "spec": {"light": True}, "threshold_us": 1000, "classes": ["low", "high"],
                       "tau": 0.06, "alpha": 0.05, "min_units": 10,
                       "full_history": {"accepted": 6, "quota": 3, "cap": 12, "batch": 6, "min_draws": 3,
                                        "salt": "s"}},
            "heldout": {"namespace": study2.HELDOUT, "design_a": {"episodes": [0, episodes]},
                        "full_history": {"episodes": [0, 3]},
                        "policies": {"episodes": [0, 4], "verify_episodes": 2}},
            "configs": {"x": {"groups": 1}}, "inputs": {"source_sha256": "code"},
            "policies": {"x": {"silent": {"method": {}, "fast_keys": [], "diagnostic": False},
                               "quantized": {"method": {}, "fast_keys": ["k"], "diagnostic": False}}}}


def head(stage):
    return {"study": "STUDY-002", "stage": stage, "condition": "x", "namespace": study2.HELDOUT,
            "protocol_sha256": "p", "source_sha256": "code"}


def design_a(episodes=80, seed=3):
    draw = random.Random(seed)
    records = []
    for e in range(episodes):
        counts = dict(COUNTS)
        if e % 16 == 0:
            counts[("dim", "high")] = 1      # a rare cell: reached in five episodes only
        branches = [{"stratum": s, "class": q, "group": 0, "tick": i, "bin": f"{s}-x-y",
                     "backlog": {"on_air_us": 0, "registered_us": 0, "requests_us": 0,
                                 "total_us": 1500 if q == "high" else 0},
                     "status": "ok", "forced_fast": True, "same_prefix": True,
                     "D": TRUTH[(s, q)] + draw.gauss(0, 0.5)} for i, (s, q) in enumerate(sorted(counts))]
        nested = {}
        for (s, q), n in counts.items():
            nested.setdefault(s, {})[q] = n
        records.append({"episode": e, "status": "ok", "cost": 1.0, "flow": {"eligible": sum(counts.values()), "dark": 5},
                        "counts": nested, "branches": branches, "ledger": {}, "run_counts": {}})
    return dict(head("design-a"), records=records)


class DesignAAnalysisTests(unittest.TestCase):
    def test_known_cell_means_masses_and_statuses_are_recovered(self):
        result = study2.analyze_design_a(protocol(), "x", design_a())
        cells, strata = result["cells"], result["strata"]
        for (s, q), truth in TRUTH.items():
            cell = cells[f"{s}#{q}"]
            if cell["se"]:
                self.assertLess(abs(cell["mean"] - truth), 4 * cell["se"], (s, q))
        self.assertEqual(cells["bright#high"]["verdict"], cs.FAST_BETTER)
        self.assertEqual(cells["bright#low"]["verdict"], cs.PRECISE_BETTER)
        self.assertEqual(cells["dim#high"]["verdict"], cs.EMPTY)
        self.assertEqual({s: v["status"] for s, v in strata.items()},
                         {"bright": cs.CONFIRMED, "normal": cs.EXCLUDED, "dim": cs.POSSIBLE})
        total = sum(COUNTS.values())
        self.assertAlmostEqual(result["mass"][cs.CONFIRMED], 25 / total, places=2)
        low, high = result["identifiable_range"]
        self.assertLessEqual(low, result["mass"][cs.CONFIRMED])
        self.assertGreaterEqual(high, result["mass"][cs.CONFIRMED] + result["mass"][cs.POSSIBLE] - 1e-9)
        self.assertAlmostEqual(result["flow"]["shares"]["eligible"], total / (total + 5), places=3)
        self.assertEqual(result["composition"]["high"]["total_us"], 1500)

    def test_a_lost_row_or_a_broken_branch_stops_the_analysis(self):
        lost = design_a()
        lost["records"][7]["branches"].pop()
        with self.assertRaisesRegex(cs.IntegrityError, "do not match"):
            study2.analyze_design_a(protocol(), "x", lost)
        broken = design_a()
        broken["records"][3]["branches"][0]["same_prefix"] = False
        with self.assertRaisesRegex(cs.IntegrityError, "own history"):
            study2.analyze_design_a(protocol(), "x", broken)
        repeated = design_a()
        repeated["records"].append(copy.deepcopy(repeated["records"][0]))
        with self.assertRaisesRegex(cs.IntegrityError, "repeated"):
            study2.analyze_design_a(protocol(), "x", repeated)
        with self.assertRaisesRegex(cs.IntegrityError, "protocol_sha256"):
            study2.check_head(design_a(), "another", protocol(), "x", "design-a")

    def test_a_failed_branch_removes_its_episode_and_is_counted(self):
        failing = design_a()
        branch = failing["records"][5]["branches"][2]
        branch.update(status="failed", error="RuntimeError: x")
        del branch["D"]
        result = study2.analyze_design_a(protocol(), "x", failing)
        self.assertEqual(result["complete_episodes"], 79)
        self.assertEqual([x["episode"] for x in result["failed"]], [5])


def full_history(spread=0.02, high_every=3):
    """Three decisions whose redraws follow the frozen procedure: twelve draws in two batches of six, every
    draw kept, every ``high_every``-th draw in the high class; the share sample is the first six draws by
    number, each class sample the first three of its class, and only sampled draws carry a paired difference."""
    draw = random.Random(5)
    plan = protocol()["design"]["full_history"]
    view, history = {"grant_delays_us": [248]}, {"digest": "abc", "events": 9}
    identity = digest({"view": view, "history": history})
    records = []
    for e, (low, high) in enumerate([(1.0, -1.0), (1.0, 1.0), (0.5, 0.6)]):
        classes = ["high" if r % high_every == 0 else "low" for r in range(12)]
        share = set(range(plan["accepted"]))
        sample = {r for q in ("low", "high") for r in [i for i, x in enumerate(classes) if x == q][:plan["quota"]]}
        draws = []
        for r, q in enumerate(classes):
            backlog = 2000 if q == "high" else 0
            entry = {"draw": r, "class": q, "backlog_us": backlog,
                     "backlog": {"on_air_us": 0, "registered_us": backlog, "requests_us": 0, "total_us": backlog},
                     "identity": identity, "in_share_sample": r in share, "in_class_sample": r in sample}
            if r in share or r in sample:
                entry["D"] = (high if q == "high" else low) + draw.gauss(0, spread)
            draws.append(entry)
        records.append({"episode": e, "status": "ok", "group": 0, "tick": 20, "bin": "dim-x-y", "stratum": "s",
                        "identity": identity, "view": view, "history": history, "tried": 12, "accepted": 12,
                        "rejected": {}, "failures": [], "draws": draws, "lacking_registration": 0})
    return dict(head("full-history"), records=records)


class FullHistoryAnalysisTests(unittest.TestCase):
    def test_opposite_rankings_under_one_history_are_found_and_kept_apart(self):
        result = study2.analyze_full_history(protocol(), "x", full_history())
        self.assertEqual(result["rows"]["0"]["status"], cs.CONFIRMED)
        self.assertEqual(result["rows"]["1"]["status"], cs.EXCLUDED)
        self.assertEqual(result["counts"][cs.CONFIRMED], 1)
        self.assertEqual(result["most_likely_overturn"], 0)
        self.assertEqual(result["example"]["first_draw_of_each_class"]["high"]["draw"], 0)
        # Shares come from the share sample alone: two of its six draws are in the high class.
        self.assertAlmostEqual(result["rows"]["0"]["cells"]["high"]["share"], 2 / 6)
        self.assertEqual(result["support"], {"both_classes_with_min_draws": 3, "both_classes_with_two_draws": 3,
                                             "decisions": 3})

    def test_redraws_that_the_frozen_procedure_cannot_produce_stop_the_analysis(self):
        cases = {
            "another history": lambda r: r["records"][1]["draws"][4].update(identity="g"),
            "no finite paired difference": lambda r: r["records"][2]["draws"][1].pop("D"),
            "repeat a draw number": lambda r: r["records"][0]["draws"][5].update(draw=4),
            "outside the": lambda r: r["records"][0]["draws"][11].update(draw=12),
            "do not make the 12 tried": lambda r: r["records"][0].update(accepted=11),
            "frozen rule does not give": lambda r: r["records"][0]["draws"][1].update(**{"class": "high"}),
            "first accepted draws": lambda r: r["records"][0]["draws"][7].update(in_class_sample=True, D=0.0),
            "outside the samples": lambda r: r["records"][0]["draws"][11].update(D=0.0),
            "disagree": lambda r: r["records"][0]["draws"][0].update(status="failed"),
        }
        for message, damage in cases.items():
            with self.subTest(message=message):
                damaged = full_history()
                damage(damaged)
                with self.assertRaisesRegex(cs.IntegrityError, message):
                    study2.analyze_full_history(protocol(), "x", damaged)
        # The identity must be the digest of the record's own view and history.
        forged = full_history()
        forged["records"][0]["view"] = {"grant_delays_us": [2000]}
        with self.assertRaisesRegex(cs.IntegrityError, "another history"):
            study2.analyze_full_history(protocol(), "x", forged)

    def test_the_batches_stop_once_the_quotas_are_met(self):
        # Every third draw high: the first batch of six holds two high draws, short of the quota of three, so
        # the procedure tries a second batch and stops at the cap of twelve.
        self.assertEqual(study2.analyze_full_history(protocol(), "x", full_history())["acceptance"]["tried"], 36)
        # Every second draw high: the first batch already holds three of each class and six accepted draws, so
        # the procedure stops after six; a record that kept trying is not one it produces.
        with self.assertRaisesRegex(cs.IntegrityError, "frozen batches stop at 6"):
            study2.analyze_full_history(protocol(), "x", full_history(high_every=2))


def policy_protocol():
    """Rules in their frozen order: silent (an empty table, the baseline's decisions), quantized (a paid rule
    with one fast key) and uninformative (an empty table with a broadcast)."""
    out = protocol()
    out["policies"]["x"] = {
        name: {"method": study2.family_method(f"{name}_k", study2.FAMILIES[name], keys, study2.DESIGN),
               "fast_keys": keys, "diagnostic": False}
        for name, keys in (("silent", []), ("quantized", ["g0|dim|smoothed_delay_us:0|symbol:1"]), ("uninformative", []))}
    return out


LEDGER = {k: 1 for k in study2.LEDGER_KEYS} | {"cpu_busy": [1]}


def baselines():
    records = [{"episode": e, "status": "ok", "cost": 1.0 + 0.01 * e,
                "ledger": {k: 2 for k in study2.LEDGER_KEYS} | {"cpu_busy": [2]}, "run_counts": {"frames": 3}}
               for e in range(4)]
    return dict(head("design-a"), records=records)


def policies():
    base = {r["episode"]: r for r in baselines()["records"]}
    records = [{"rule": "always_precise", "episode": e, "reused_from": "design_a"} for e in range(4)]
    records += [{"rule": "silent", "episode": e, "reused_from": "always_precise"} for e in range(4)]
    records += [{"rule": "quantized", "episode": e, "status": "ok", "cost": 0.9 + 0.01 * e, "ledger": LEDGER,
                 "counts": {"frames": 3}} for e in range(4)]
    records += [{"rule": "uninformative", "episode": e, "status": "ok", "cost": 1.2, "ledger": LEDGER,
                 "counts": {"frames": 3}} for e in range(4)]
    verification = {"silent": {"equivalent_to": "always_precise", "passed": True, "episodes": [
        {"episode": e, "same": True, "status": "ok", "cost": base[e]["cost"], "ledger": base[e]["ledger"],
         "counts": base[e]["run_counts"]} for e in (0, 1)]}}
    return dict(head("policies"), records=records, verification=verification)


class PolicyAnalysisTests(unittest.TestCase):
    def test_reused_rules_pair_exactly_and_paid_rules_pay(self):
        result = study2.analyze_policies(policy_protocol(), "x", policies(), baselines())
        self.assertTrue(result["contrasts"]["silent-vs-always_precise"]["identical"])
        gain = result["contrasts"]["quantized-vs-silent"]["interval"]
        self.assertAlmostEqual(gain["mean"], 0.1)
        self.assertEqual(result["rules"]["silent"]["reused_from"], "always_precise")
        self.assertEqual((result["rules"]["silent"]["information"], result["rules"]["silent"]["reads_light"]),
                         ("augmented", True))

    def test_a_reuse_the_frozen_design_does_not_allow_stops_the_analysis(self):
        def own_runs_reused_from(rule, source):
            def damage(document):
                document["records"] = [r for r in document["records"] if r["rule"] != rule] + [
                    {"rule": rule, "episode": e, "reused_from": source} for e in range(4)]
            return damage

        def verification(**changes):
            def damage(document):
                document["verification"]["silent"]["episodes"][1].update(changes)
            return damage

        cases = {
            # The review's case: a paid rule passed off as design A's baselines, with no verification.
            "only always precise may reuse design A": own_runs_reused_from("quantized", "design_a"),
            "not an earlier rule with runs of its own": own_runs_reused_from("silent", "uninformative"),
            "do not make the same decisions": own_runs_reused_from("uninformative", "quantized"),
            "differs from always_precise on verification episodes \\[1\\]": verification(cost=1.5),
            "keeps no outcomes": lambda d: d["verification"]["silent"].update(
                episodes=[{"episode": e, "same": True} for e in (0, 1)]),
            "does not cover the frozen episodes": lambda d: d["verification"]["silent"].update(
                episodes=d["verification"]["silent"]["episodes"][:1]),
            "without a verification": lambda d: d.update(verification={}),
            "mixes its own runs": lambda d: d["records"][-1].update(reused_from="quantized"),
            "planned runs are missing": lambda d: d.update(records=[r for r in d["records"] if (r["rule"], r["episode"])
                                                                    != ("quantized", 2)]),
            "is repeated": lambda d: d["records"].append(dict(d["records"][0])),
            "no complete outcome": lambda d: d["records"][9].update(cost=float("nan")),
        }
        for message, damage in cases.items():
            with self.subTest(message=message):
                damaged = policies()
                damage(damaged)
                with self.assertRaisesRegex(cs.IntegrityError, message):
                    study2.analyze_policies(policy_protocol(), "x", damaged, baselines())

    def test_an_audit_of_the_frozen_code_supplies_outcomes_the_stage_did_not_keep(self):
        bare = policies()
        kept = bare["verification"]["silent"]["episodes"]
        bare["verification"]["silent"]["episodes"] = [{"episode": r["episode"], "same": True} for r in kept]
        audit = {"rules": {"silent": {"equivalent_to": "always_precise", "episodes": kept}}}
        result = study2.analyze_policies(policy_protocol(), "x", bare, baselines(), audit)
        self.assertTrue(result["contrasts"]["silent-vs-always_precise"]["identical"])
        audit["rules"]["silent"]["episodes"] = [dict(kept[0]), dict(kept[1], ledger=LEDGER)]
        with self.assertRaisesRegex(cs.IntegrityError, "differs"):
            study2.analyze_policies(policy_protocol(), "x", bare, baselines(), audit)


# --- the review's counterexamples on copies of the committed records -------------------------------------


class CommittedRecordTests(unittest.TestCase):
    """The review edited copies of the committed held-out records; the analysis must refuse each copy, from the
    command line too, and publish nothing. The committed records themselves pass every check."""

    @classmethod
    def setUpClass(cls):
        cls.protocol = study2.read_json(ROOT / study2.PROTOCOL_PATH)
        cls.heldout = ROOT / study2.HELDOUT_DIR

    def document(self, name):
        return study2.read_json(self.heldout / name)

    def test_repeated_redraws_of_decision_119_are_refused(self):
        document = self.document("slow_cpu_full_history.json")
        record = next(r for r in document["records"] if r["episode"] == 119)
        result = study2.analyze_full_history(self.protocol, "slow_cpu", document)
        self.assertEqual(result["rows"]["119"]["status"], cs.POSSIBLE)
        donors = {"low": next(d for d in record["draws"] if d["draw"] == 1),
                  "high": next(d for d in record["draws"] if d["draw"] == 7)}
        self.assertAlmostEqual(donors["low"]["D"], 0.66337439, places=7)
        self.assertAlmostEqual(donors["high"]["D"], -0.24567114, places=7)
        for d in record["draws"]:
            if d["in_class_sample"]:
                donor = donors[d["class"]]
                d.update({k: copy.deepcopy(donor[k]) for k in ("draw", "D", "backlog_us", "backlog")})
        with self.assertRaisesRegex(cs.IntegrityError, "decision 119: kept draws repeat a draw number"):
            study2.analyze_full_history(self.protocol, "slow_cpu", document)

    def test_sample_flags_must_be_booleans_even_outside_the_quota(self):
        record = self.document("slow_cpu_full_history.json")["records"][0]
        plan = self.protocol["design"]["full_history"]
        threshold = self.protocol["design"]["threshold_us"]
        for field in ("in_class_sample", "in_share_sample"):
            draw = next(d for d in record["draws"] if not d[field])
            for value in ("false", 0, None):
                with self.subTest(field=field, value=value):
                    draw[field] = value
                    with self.assertRaisesRegex(cs.IntegrityError, "share or class sample"):
                        study2.check_redraws(record, plan, threshold, "flag regression")
            draw[field] = False

    def test_a_paid_rule_passed_off_as_design_a_is_refused_from_the_command_line(self):
        import io
        import shutil
        import tempfile
        from contextlib import redirect_stderr, redirect_stdout

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for path in self.heldout.glob("*.json"):
                shutil.copy(path, folder / path.name)
            document = self.document("slow_cpu_policies.json")
            document["records"] = [r if r["rule"] != "quantized" else
                                   {"rule": r["rule"], "episode": r["episode"], "reused_from": "design_a"}
                                   for r in document["records"]]
            study2.write_json(folder / "slow_cpu_policies.json", document, records_key="records")
            out = folder / "results.json"
            arguments = ["analyze", "--protocol", str(ROOT / study2.PROTOCOL_PATH), "--heldout", str(folder),
                         "--audit", str(ROOT / study2.REVISION_DIR / "audit"), "--out", str(out)]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as error, \
                    self.assertRaises(SystemExit) as stopped:
                study2.main(arguments)
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn("only always precise may reuse design A", error.getvalue())
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
