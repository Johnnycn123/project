"""STUDY-003's analysis entry: the integrity of the held-out records and of every input file, the contrasts,
verdicts and antecedent readings, and the hand reconstruction of V and I from four cells' raw costs."""

import copy
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from autonomy_lab import ladder_profile as lp
from autonomy_lab import study3 as s3
from autonomy_lab import study3_analysis as a
from autonomy_lab import study3_cli
from autonomy_lab.study import digest, read_json, sha256_file, write_json

DELTA = 0.05
# Four episodes; per arm a base cost plus small episode effects. The paid broadcast costs 0.01 in either action
# set, its content pays 0.004 only with exclusive actions, so I = 0.004 per episode.
BASE = {"exclusive-silent": 1.30, "exclusive-null": 1.31, "exclusive-quantized": 1.306, "exclusive-free": 1.296,
        "progressive-silent": 1.25, "progressive-null": 1.26, "progressive-quantized": 1.26, "progressive-free": 1.25,
        "always_precise": 1.30, "always_progressive": 1.40, "anchor_precise": 1.32}
NOISE = [0.0, 0.02, -0.01, 0.005]


def diagnostics(arm: str) -> dict:
    progressive = arm.startswith("progressive") or arm == "always_progressive"
    action = "progressive" if progressive else "precise"
    counts = {f"frames|{action}": 1000, f"sent|{action}|{'refine' if progressive else 'precise'}": 600,
              f"sent|{action}|{'fast' if progressive else 'precise'}": 400, f"ready|{action}|fast": 1000}
    cpu = {f"busy_us|{action}|{'fast' if progressive else 'precise'}": 100000}
    if progressive:
        counts.update({"progressive|refined_sent": 450, "progressive|coarse_sent_refine_later": 550})
        cpu["busy_us|progressive|refine"] = 300000
    else:
        cpu["busy_us|precise|precise"] = 1500000
    return {"counts": counts, "cpu": cpu, "by_symbol": {f"None|{action}": 1000}, "by_delay": {f"0|{action}": 1000},
            "waits_us": {action: [600, 100, 100, 100, 50, 40, 10]}, "first_job_delay_us": {action: [1000, 0, 0, 0, 0, 0, 0]},
            "wait_edges_us": [250, 500, 1000, 2000, 4000, 8000], "delay_cuts_us": [300, 700, 1500, 3000]}


def protocol() -> dict:
    arms = {arm: {"method": {"name": arm}, "profile": "ladder"} for arm in s3.ARMS}
    inputs = {"run_sha256": "r" * 64, "plan_sha256": sha256_file(s3.PLAN_PATH),
              "selection_sha256": sha256_file(s3.SELECTION_PATH), "opportunity_sha256": sha256_file(s3.OPPORTUNITY_PATH)}
    return {"heldout": {"namespace": "test-heldout", "episodes": [0, 4], "diagnose": True},
            "main_condition": {"name": "poisson0.35-cpu2", "spec": {}, "thresholds_us": [1308, 2434],
                               "status": "covered", "config": {"test": True}},
            "working_point": "c8s4-r4w4", "arms": arms, "arm_order": list(s3.ARMS),
            "contrasts": {"primary": s3.PRIMARY + [["I", "V_exclusive", "V_progressive"]], "secondary": s3.SECONDARY},
            "metric": {"delta_J": DELTA, "level": s3.LEVEL}, "inputs": inputs}


def write_heldout(directory: Path, proto: dict, protocol_sha: str, *, mutate=None) -> None:
    manifest = {"protocol_sha256": protocol_sha, "run_sha256": proto["inputs"]["run_sha256"], "run_id": "test",
                "arms": {}}
    for arm in proto["arm_order"]:
        records = []
        action = "progressive" if arm.startswith("progressive") or arm == "always_progressive" else "precise"
        for e in range(4):
            records.append({"episode": e, "status": "ok", "cost": BASE[arm] + NOISE[e],
                            "method_sha256": digest(proto["arms"][arm]["method"]),
                            "config_sha256": digest(proto["main_condition"]["config"]),
                            "group_costs": [1.0, 1.0, 1.0], "counts": {"missed_ticks": 10, action: 1005},
                            "metrics": {"rms_position_mm": 3.0, "rms_speed_mm_s": 15.0, "rms_control_mm_s2": 400.0,
                                        "mean_age_us": 6000.0, "worst_group_cost": 1.5, "group_failures": 0},
                            "ledger": {**{k: 1000 for k in a.LEDGER_KEYS}, "cpu_busy": [10, 20, 30]},
                            "diagnostics": diagnostics(arm)})
        document = {"protocol_sha256": protocol_sha, "run_sha256": proto["inputs"]["run_sha256"], "run_id": "test",
                    "arm": arm, "namespace": proto["heldout"]["namespace"], "condition": proto["main_condition"]["name"],
                    "records": records}
        if mutate:
            mutate(arm, document)
        lp.write_gz(directory / f"{arm}.json.gz", document)
        manifest["arms"][arm] = {"file_sha256": sha256_file(directory / f"{arm}.json.gz")}
    write_json(directory / "manifest.json", manifest)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.protocol = protocol()
        write_json(self.directory / "protocol.json", self.protocol)
        self.sha = sha256_file(self.directory / "protocol.json")

    def tearDown(self):
        shutil.rmtree(self.directory)

    def run_analysis(self):
        return a.analyze(self.protocol, self.sha, self.directory)

    def test_contrasts_verdicts_readings_and_the_hand_reconstruction(self):
        write_heldout(self.directory, self.protocol, self.sha)
        results = self.run_analysis()
        contrasts = results["contrasts"]
        self.assertAlmostEqual(contrasts["V_exclusive"]["adjusted"]["mean"], 1.30 - 1.306)
        self.assertAlmostEqual(contrasts["V_progressive"]["adjusted"]["mean"], 1.25 - 1.26)
        self.assertAlmostEqual(contrasts["I"]["adjusted"]["mean"], 0.004)
        self.assertAlmostEqual(contrasts["content_exclusive"]["nominal"]["mean"], 1.31 - 1.306)
        self.assertLess(max(results["decomposition_residual"].values()), 1e-12)
        self.assertEqual(results["hypotheses"]["H3"]["sign"], "positive")
        self.assertEqual(results["hypotheses"]["H3"]["size"], "practically equivalent to zero")
        self.assertIn("not supported", results["hypotheses"]["H2"]["V_exclusive"])
        # The main condition's opportunity ratio is 0.17: H2's antecedent is not covered.
        self.assertEqual(results["hypotheses"]["H2"]["antecedent"], "condition not covered")
        # Without a named reference arm both readings of the original wording are reported.
        self.assertEqual(results["hypotheses"]["H3"]["reading_arms"], ["always_progressive", "progressive-silent"])
        self.assertEqual(set(results["antecedent_readings"]), {"always_progressive", "progressive-silent"})
        reconstruction = results["reconstruction"]
        costs = reconstruction["costs"]
        self.assertEqual(reconstruction["I"], (costs["exclusive-silent"] - costs["exclusive-quantized"])
                         - (costs["progressive-silent"] - costs["progressive-quantized"]))
        self.assertTrue(all(reconstruction["matches"].values()))
        mech = results["arms"]["always_progressive"]["mechanism"]
        self.assertAlmostEqual(mech["in_time_share"], 0.45)
        self.assertEqual(mech["warmup_actions"]["progressive"], 4 * 5)
        self.assertEqual(results["use"]["progressive-quantized"]["sends"], 4 * 1000)
        self.assertEqual(set(results["inputs_verified"]), {"plan", "selection", "opportunity"})

    def test_labels_and_verdicts_at_their_boundaries(self):
        self.assertEqual(a.labels({"low": -0.01, "high": 0.02}, DELTA), ["equivalent"])
        self.assertEqual(a.labels({"low": -0.06, "high": 0.02}, DELTA), ["insufficient precision"])
        self.assertEqual(a.labels({"low": 0.01, "high": 0.09}, DELTA), [])
        self.assertEqual(a.h2_verdict({"low": 0.051, "high": 0.2}, DELTA), "meaningful net gain")
        self.assertEqual(a.h2_verdict({"low": -0.1, "high": -0.01}, DELTA), "net gain of delta_J not supported; net loss")
        self.assertEqual(a.h2_verdict({"low": 0.01, "high": 0.06}, DELTA), "undecided")
        self.assertEqual(a.h3_sign({"low": 0.0, "high": 0.1}), "undecided")
        self.assertEqual(a.h3_size({"low": -0.2, "high": -0.06}, DELTA), "meaningful, negative")
        self.assertEqual(a.h3_size({"low": 0.01, "high": 0.06}, DELTA), "size not established")

    def test_a_failed_run_removes_its_episode_from_every_contrast(self):
        def fail(arm, document):
            if arm == "exclusive-null":
                document["records"][2] = {key: document["records"][2][key] for key in
                                          ("episode", "method_sha256", "config_sha256")}
                document["records"][2].update(status="failed", error="RuntimeError: test")
        write_heldout(self.directory, self.protocol, self.sha, mutate=fail)
        results = self.run_analysis()
        self.assertEqual(results["episodes"], {"planned": 4, "complete": 3, "incomplete": [2]})
        self.assertEqual(results["arms"]["exclusive-null"]["failed"], 1)
        self.assertEqual(results["contrasts"]["V_exclusive"]["adjusted"]["n"], 3)

    def test_records_that_are_not_the_planned_runs_stop_the_analysis(self):
        cases = {
            "missing": lambda arm, d: d["records"].pop() if arm == "always_precise" else None,
            "repeated": lambda arm, d: d["records"].append(copy.deepcopy(d["records"][0])) if arm == "exclusive-free" else None,
            "unplanned": lambda arm, d: d["records"][0].update(episode=9) if arm == "progressive-null" else None,
            "method": lambda arm, d: d["records"][1].update(method_sha256="0" * 64) if arm == "progressive-free" else None,
            "namespace": lambda arm, d: d.update(namespace="other") if arm == "anchor_precise" else None,
            "protocol": lambda arm, d: d.update(protocol_sha256="0" * 64) if arm == "exclusive-silent" else None,
            "cost": lambda arm, d: d["records"][3].update(cost=float("nan")) if arm == "exclusive-quantized" else None,
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                write_heldout(self.directory, self.protocol, self.sha, mutate=mutate)
                with self.assertRaises(a.IntegrityError):
                    self.run_analysis()
        write_heldout(self.directory, self.protocol, self.sha)
        (self.directory / "always_progressive.json.gz").write_bytes(
            (self.directory / "always_precise.json.gz").read_bytes())
        with self.assertRaises(a.IntegrityError):
            self.run_analysis()

    def test_inputs_other_than_the_frozen_files_stop_the_analysis(self):
        write_heldout(self.directory, self.protocol, self.sha)
        plan = read_json(s3.PLAN_PATH)
        plan["opportunity"]["in_time_band"] = [0.0, 1.0]
        changed = self.directory / "plan.json"
        write_json(changed, plan)
        with mock.patch.object(s3, "PLAN_PATH", changed):
            with self.assertRaises(a.IntegrityError):
                self.run_analysis()
        broken = copy.deepcopy(self.protocol)
        del broken["inputs"]["opportunity_sha256"]
        with self.assertRaises(a.IntegrityError):
            a.analyze(broken, self.sha, self.directory)

    def test_the_command_exits_2_and_writes_nothing_on_bad_records(self):
        write_heldout(self.directory, self.protocol, self.sha,
                      mutate=lambda arm, d: d["records"].pop() if arm == "always_precise" else None)
        out = self.directory / "results.json"
        args = type("Args", (), {"protocol": str(self.directory / "protocol.json"), "heldout": str(self.directory),
                                 "out": str(out), "compare_frozen": "", "original": False})()
        with redirect_stdout(StringIO()) as printed:
            self.assertEqual(a.command_analyze(args), 2)
        self.assertIn("analysis stopped", printed.getvalue())
        self.assertFalse(out.exists())
        write_heldout(self.directory, self.protocol, self.sha)
        with redirect_stdout(StringIO()):
            self.assertEqual(a.command_analyze(args), 0)
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["episodes"]["complete"], 4)

    def test_figures_render_from_the_results(self):
        write_heldout(self.directory, self.protocol, self.sha)
        results = self.run_analysis()
        contrasts = a.contrasts_figure(results)
        self.assertIn("交互差 I", contrasts)
        self.assertTrue(contrasts.startswith("<svg") and contrasts.rstrip().endswith("</svg>"))
        mechanism = a.mechanism_figure(results)
        self.assertIn("精化结果", mechanism)
        # The surface, four legend keys, one segment per precise arm and two (refined, coarse) per progressive arm.
        progressive = sum(arm.startswith("progressive") or arm == "always_progressive" for arm in s3.ARMS)
        self.assertEqual(mechanism.count("<rect"), 1 + 4 + (len(s3.ARMS) - progressive) + 2 * progressive)


def arms_with(reference_share, refine=300.0, precise=1500.0):
    return {"always_progressive": {"mechanism": {"refine_mean_service_us": refine, "in_time_share": reference_share}},
            "always_precise": {"mechanism": {"precise_mean_service_us": precise}}}


class AntecedentTests(unittest.TestCase):
    opportunity = {"low_increment": True, "outcome": {"status": "covered", "main": "c"},
                   "conditions": {"c": {"in_time_share": 0.4}}}
    selection = {"status": "selected"}
    band = [0.25, 0.75]

    def reading(self, arms, opportunity=None, selection=None):
        return a.environment(arms, opportunity or self.opportunity, selection or self.selection, "c", self.band,
                             "always_progressive")

    def test_every_condition_must_hold_for_coverage(self):
        self.assertTrue(self.reading(arms_with(0.4))["covered"])
        self.assertFalse(self.reading(arms_with(0.9))["covered"])
        self.assertFalse(self.reading(arms_with(0.4, refine=600.0))["covered"])

    def test_an_uncovered_perception_or_preselection_is_not_rescued_by_the_held_out_share(self):
        not_feasible = self.reading(arms_with(0.4), selection={"status": "not covered"})
        self.assertEqual((not_feasible["overlap_heldout"], not_feasible["covered"]), (True, False))
        opportunity = copy.deepcopy(self.opportunity)
        opportunity["outcome"]["status"] = "not covered"
        self.assertFalse(self.reading(arms_with(0.4), opportunity=opportunity)["covered"])
        opportunity = copy.deepcopy(self.opportunity)
        opportunity["outcome"]["main"] = "other"
        self.assertFalse(self.reading(arms_with(0.4), opportunity=opportunity)["covered"])

    def test_a_zero_denominator_leaves_the_share_undefined(self):
        reading = self.reading(arms_with(None, refine=None))
        self.assertEqual((reading["heldout_in_time_share"], reading["overlap_heldout"], reading["covered"]),
                         (None, False, False))
        empty = {"frames": {"precise": 10}, "refined_sent": 0, "coarse_sent": 0, "warmup_actions": {"progressive": 0},
                 "episodes_choosing": {"progressive": 0}, "episodes_warmup_only": {"progressive": 0}}
        self.assertEqual(a.use_of(empty)["in_time_share"], None)
        self.assertEqual(a._num(None), "未定义")


class OriginalRoundTests(unittest.TestCase):
    """The committed original freeze, reanalysed: its numbers stay, its H3 wording is read both ways, and a
    replaced input stops the command without output."""

    def args(self, out):
        return type("Args", (), {"protocol": str(s3.PROTOCOL_PATH), "heldout": str(s3.HELDOUT_DIR), "out": str(out),
                                 "compare_frozen": str(a.FROZEN_RESULTS_PATH), "original": False})()

    def test_the_reanalysis_keeps_every_number_and_reads_the_antecedent_both_ways(self):
        directory = Path(tempfile.mkdtemp())
        try:
            out = directory / "original.json"
            with redirect_stdout(StringIO()):
                self.assertEqual(a.command_analyze(self.args(out)), 0)
            results = read_json(out)
            self.assertTrue(results["frozen_era"]["identical"])
            readings = results["antecedent_readings"]
            self.assertTrue(readings["always_progressive"]["covered"])
            self.assertFalse(readings["progressive-silent"]["covered"])
            self.assertEqual(results["hypotheses"]["H3"]["antecedent"], "ambiguous")
            self.assertIsNone(results["use"]["progressive-quantized"]["in_time_share"])
            self.assertEqual(results["interaction"]["nonzero_I"], 104)
            self.assertEqual(results["interaction"]["progressive_silent_warmup_only_episodes"],
                             [21, 56, 57, 82, 86, 95, 123, 143, 189])
            self.assertEqual(results, read_json(a.ORIGINAL_REANALYSIS_PATH))
        finally:
            shutil.rmtree(directory)

    def test_replaced_opportunity_statistics_stop_the_analysis(self):
        # The review's counterexample: H2 and H3 would swap their coverage if the copy were read.
        directory = Path(tempfile.mkdtemp())
        try:
            opportunity = read_json(s3.OPPORTUNITY_PATH)
            opportunity["conditions"]["poisson0.35-cpu2"].update(h2_ratio=1.0, h2_same_order=True)
            opportunity["low_increment"] = False
            replaced = directory / "opportunity.json"
            write_json(replaced, opportunity)
            out = directory / "results.json"
            with mock.patch.object(s3, "OPPORTUNITY_PATH", replaced), redirect_stdout(StringIO()) as printed:
                self.assertEqual(a.command_analyze(self.args(out)), 2)
            self.assertIn("opportunity", printed.getvalue())
            self.assertFalse(out.exists())
        finally:
            shutil.rmtree(directory)

    def test_original_cli_honours_explicit_output_and_checks_even_unused_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            default, chosen = Path(directory) / "default.json", Path(directory) / "chosen.json"
            with mock.patch.object(a, "ORIGINAL_REANALYSIS_PATH", default):
                for field in ("PILOT_PATH", "RANK_PATH"):
                    with self.subTest(field=field), mock.patch.object(s3, field, s3.OPPORTUNITY_PATH):
                        self.assertEqual(study3_cli.main(["analyze", "--original", "--out", str(chosen)]), 2)
                        self.assertFalse(default.exists())
                        self.assertFalse(chosen.exists())
                self.assertEqual(study3_cli.main(["analyze", "--original", "--out", str(chosen)]), 0)
                self.assertFalse(default.exists())
                self.assertEqual(set(read_json(chosen)["inputs_verified"]), set(a.ORIGINAL_ROLES))

    def test_results_of_another_protocol_stop_the_tables(self):
        directory = Path(tempfile.mkdtemp())
        try:
            mixed = read_json(a.ORIGINAL_REANALYSIS_PATH)
            mixed["protocol_sha256"] = "0" * 64
            write_json(directory / "original.json", mixed)
            args = type("Args", (), {"original_protocol": str(s3.PROTOCOL_PATH),
                                     "original_results": str(directory / "original.json"),
                                     "protocol": str(directory / "none.json"), "results": str(directory / "none.json"),
                                     "out": str(directory / "tables.md")})()
            with redirect_stdout(StringIO()):
                self.assertEqual(a.command_tables(args), 2)
            self.assertFalse((directory / "tables.md").exists())
        finally:
            shutil.rmtree(directory)


class SamePrefixTraceTests(unittest.TestCase):
    def test_the_hidden_arrival_moves_the_grant_after_the_refinement_without_changing_the_decision(self):
        main = s3.main_condition()
        protocol = {"main_condition": {"name": main["name"], "config": s3.config_to_dict(main["config"]),
                                       "thresholds_us": main["thresholds_us"]}}
        document = a.same_prefix_trace(protocol, episode=0, group=2)
        before = document["runs"]["grant_before_refinement"]
        after = document["runs"]["grant_after_refinement"]
        self.assertTrue(document["same_view"])
        self.assertEqual((before["delivered"][1], after["delivered"][1]), ("fast", "refine"))
        refined_at = dict((path, at) for at, path in before["published"])["refine"]
        self.assertLess(before["transaction"]["data_start_us"], refined_at)
        self.assertGreaterEqual(after["transaction"]["data_start_us"],
                                dict((path, at) for at, path in after["published"])["refine"])
        self.assertIn("<svg", a.trace_figure(document))


if __name__ == "__main__":
    unittest.main()
