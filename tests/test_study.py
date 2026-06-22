import contextlib
import copy
import io
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from autonomy_lab import stats
from autonomy_lab import study

ROOT = Path(study.__file__).resolve().parents[2]
COUNT_KEYS = ("missed_ticks", "refine_dropped", "superseded", "skipped_cpu", "precise", "progressive", "fast")


def synthetic_protocol(episodes=4, conditions=("poisson",), **base_changes):
    """The fields of a frozen protocol that the plan, the analysis and the held-out command read."""
    return {
        "base_config": study.config_to_dict(replace(study.BASE, **base_changes)),
        "conditions": {c: study.CONDITIONS[c] for c in conditions},
        "arms": {c: {arm: study.candidates(arm)[0].describe() for arm in study.ARMS} for c in conditions},
        "primary": {"allowed_off": {c: {"exclusive": "r0_silent", "progressive": "r1_silent"} for c in conditions}},
        "metric": {"delta_J": 0.05},
        "episodes_per_condition": {c: episodes for c in conditions},
        "heldout": {"namespace": "heldout", "first_episode": 0, "fidelity": "replay"},
        "inputs": {"source_sha256": "c0de" * 16},
    }


def synthetic_episodes(protocol, protocol_sha256, cost=lambda condition, arm, episode: 1.0, feedback=10):
    """Stored episodes exactly as the plan wants them, with the given costs."""
    records = []
    for (condition, arm, episode), (method, config) in study.planned_runs(protocol).items():
        records.append({"condition": condition, "namespace": "heldout", "episode": episode, "arm": arm,
                        "status": "ok", "run_id": "run-1", "method_sha256": method, "config_sha256": config,
                        "cost": cost(condition, arm, episode), "group_costs": [1.0, 1.0, 1.0],
                        "metrics": {"rms_position_mm": 1.0, "rms_speed_mm_s": 1.0, "rms_control_mm_s2": 1.0,
                                    "mean_age_us": 1.0, "worst_group_cost": 1.0, "group_failures": 0},
                        "counts": {k: 0 for k in COUNT_KEYS},
                        "ledger": {"feedback": feedback, "window_us": [0, 1000]}})
    return {"protocol_sha256": protocol_sha256, "source_sha256": protocol["inputs"]["source_sha256"],
            "run_id": "run-1", "namespace": "heldout",
            "episodes": {c: study.planned_episodes(protocol, c) for c in protocol["conditions"]},
            "records": records}


def review_cost(condition, arm, episode):
    """The evidence review's counterexample: every J is 1 except r0_silent in the fourth episode."""
    return 5.0 if (arm, episode) == ("r0_silent", 3) else 1.0


def find(document, condition, arm, episode):
    return next(r for r in document["records"] if (r["condition"], r["arm"], r["episode"]) == (condition, arm, episode))


class StatisticsTests(unittest.TestCase):
    def test_t_quantiles_match_reference_tables(self):
        for df, reference in ((1, 12.7062), (2, 4.3027), (5, 2.5706), (10, 2.2281), (30, 2.0423), (120, 1.9799)):
            with self.subTest(df=df):
                self.assertAlmostEqual(stats.t_quantile(0.975, df), reference, places=3)
        self.assertAlmostEqual(stats.t_quantile(0.025, 10), -2.2281, places=3)
        self.assertAlmostEqual(stats.t_cdf(0.0, 7), 0.5)
        with self.assertRaises(ValueError):
            stats.t_quantile(1.0, 3)

    def test_paired_intervals_use_episode_differences(self):
        interval = stats.mean_interval([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual((interval.n, interval.mean), (5, 3.0))
        self.assertAlmostEqual(interval.sd, math.sqrt(2.5))
        self.assertAlmostEqual(interval.high - interval.mean, 2.7764 * math.sqrt(2.5) / math.sqrt(5), places=3)
        pairs = stats.paired([5.0, 6.0, 7.5], [4.0, 5.5, 6.5])
        self.assertAlmostEqual(pairs.mean, (1.0 + 0.5 + 1.0) / 3)
        with self.assertRaises(ValueError):
            stats.paired([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            stats.mean_interval([1.0])

    def test_episodes_for_a_target_half_width(self):
        n = stats.episodes_for_half_width(1.0, 0.25)
        self.assertLessEqual(stats.t_quantile(0.975, n - 1) / math.sqrt(n), 0.25)
        self.assertGreater(stats.t_quantile(0.975, n - 2) / math.sqrt(n - 1), 0.25)
        self.assertEqual(stats.episodes_for_half_width(1.0, 0.01, cap=50), 50)


class DesignTests(unittest.TestCase):
    def test_every_arm_gets_the_same_tuning_budget_and_its_own_signal(self):
        for arm in study.ARMS:
            options = study.candidates(arm)
            with self.subTest(arm=arm):
                self.assertLessEqual(len(options), 12)
                self.assertEqual({m.name for m in options}, {arm})
                self.assertEqual({m.progressive for m in options}, {arm.startswith("r1")})
                self.assertEqual({m.oracle for m in options}, {arm.endswith("oracle")})
                for method in options:
                    self.assertEqual(study.method_from_dict(method.describe()), method)
        self.assertEqual({m.feedback for m in study.candidates("r0_filler")}, {"uninformative"})
        self.assertEqual({m.feedback for m in study.candidates("r1_oracle")}, {"silent"})
        with self.assertRaises(ValueError):
            study.candidates("r2_magic")

    def test_conditions_change_only_their_declared_factors(self):
        base = study.BASE
        for name, spec in study.CONDITIONS.items():
            config = study.config_for(name)
            with self.subTest(condition=name):
                self.assertEqual((config.traffic.kind, config.traffic.load), (spec["traffic"]["kind"],
                                                                             spec["traffic"]["load"]))
                self.assertEqual(config.cpu_scale, spec.get("cpu_scale", 1.0))
                self.assertEqual((config.groups, config.ticks, config.period_us),
                                 (base.groups, base.ticks, base.period_us))
                self.assertEqual(replace(config.traffic, kind=base.traffic.kind, load=base.traffic.load),
                                 base.traffic)

    def test_contrasts_are_paired_by_episode_and_need_every_planned_run(self):
        arms = {arm: {e: 1.0 for e in range(3)} for arm in study.ARMS}
        arms["r0_silent"] = {0: 2.0, 1: 3.0, 2: 4.0}
        arms["r0_quantized"] = {0: 1.5, 1: 2.0, 2: 4.5}
        result = study.differences({"poisson": arms}, [0, 1, 2])["poisson"]
        self.assertEqual(result["episodes"], [0, 1, 2])
        self.assertEqual(result["contrasts"]["V_exclusive"], [0.5, 1.0, -0.5])
        self.assertEqual(result["contrasts"]["V_progressive"], [0.0, 0.0, 0.0])
        self.assertEqual(result["contrasts"]["interaction"], [0.5, 1.0, -0.5])
        self.assertEqual(result["contrasts"]["refinement_effect_silent"], [1.0, 2.0, 3.0])
        for change in ("extra episode", "missing episode", "missing arm"):
            broken = copy.deepcopy(arms)
            if change == "extra episode":
                broken["r1_silent"][3] = 9.0
            elif change == "missing episode":
                del broken["r0_filler"][2]
            else:
                del broken["r1_oracle"]
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.differences({"poisson": broken}, [0, 1, 2])

    def test_repeated_or_failed_runs_never_enter_the_cost_table(self):
        document = synthetic_episodes(synthetic_protocol(2), "p")
        records = document["records"]
        self.assertEqual(study.costs_by(records)["poisson"]["r0_silent"], {0: 1.0, 1: 1.0})
        with self.assertRaisesRegex(ValueError, "more than once"):
            study.costs_by(records + [dict(records[0], cost=7.0)])
        failed = dict(records[0], status="failed", error="ValueError: boom")
        with self.assertRaisesRegex(ValueError, "failed"):
            study.costs_by([failed])

    def test_analysis_recomputes_means_and_verdicts_from_episode_records(self):
        protocol = synthetic_protocol(6)
        protocol["primary"]["allowed_off"]["poisson"]["exclusive"] = "r0_quantized"

        def cost(condition, arm, episode):
            return 1.0 + 0.001 * episode + (0.2 if arm == "r0_silent" else 0.0) + (0.01 if "filler" in arm else 0)

        records = synthetic_episodes(protocol, "p", cost)["records"]
        result = study.analyze(records, protocol)["conditions"]["poisson"]
        self.assertAlmostEqual(result["contrasts"]["V_exclusive"]["mean"], 0.2)
        self.assertEqual(result["verdicts"]["V_exclusive"], "meaningful gain")
        self.assertEqual(result["verdicts"]["V_progressive"], "equivalent within delta_J")
        self.assertAlmostEqual(result["contrasts"]["broadcast_cost_exclusive"]["mean"], 0.01 - 0.2)
        self.assertAlmostEqual(result["allowed_off"]["exclusive"]["mean"], 0.2)
        self.assertEqual(result["allowed_off"]["progressive"]["chosen"], "r1_silent")
        self.assertAlmostEqual(result["secondary_means"]["r0_silent"]["feedback_share"], 0.01)
        self.assertEqual((result["planned_episodes"], result["complete_episodes"], result["status"]),
                         (6, 6, "complete"))


class IntegrityTests(unittest.TestCase):
    """The evidence review's counterexample and its neighbours: one condition, four planned episodes."""

    def setUp(self):
        self.protocol = synthetic_protocol(4)
        self.sha = "ab" * 32
        self.document = synthetic_episodes(self.protocol, self.sha, review_cost)

    def check(self, document=None):
        return study.check_episodes(self.protocol, self.sha, self.document if document is None else document)

    def assertRefused(self, pattern, document=None):
        with self.assertRaisesRegex(study.IntegrityError, pattern):
            self.check(document)

    def test_the_complete_counterexample_keeps_four_episodes_and_an_open_verdict(self):
        self.assertEqual(self.check(), [])
        result = study.analyze(self.document["records"], self.protocol)["conditions"]["poisson"]
        self.assertEqual((result["episodes"], result["complete_episodes"], result["status"]), (4, 4, "complete"))
        self.assertAlmostEqual(result["contrasts"]["V_exclusive"]["mean"], 1.0)
        self.assertEqual(result["verdicts"]["V_exclusive"], "undetermined")

    def test_a_missing_control_row_is_refused_instead_of_dropping_the_episode(self):
        self.document["records"].remove(find(self.document, "poisson", "r0_filler", 3))
        self.assertRefused(r"1 planned runs are missing, first \[\('poisson', 'r0_filler', 3\)\]")
        # The analysis itself, called without the check, refuses the shrunken pairing as well.
        with self.assertRaisesRegex(ValueError, "r0_filler: episodes \\[3\\]"):
            study.analyze(self.document["records"], self.protocol)

    def test_another_protocol_or_code_fingerprint_is_refused(self):
        self.document["protocol_sha256"] = "0" * 64
        self.assertRefused("name protocol 0{64}, not " + self.sha)
        self.document["protocol_sha256"] = self.sha
        self.document["source_sha256"] = "1" * 64
        self.assertRefused("ran code 1{64}, not the frozen")

    def test_repeated_and_unplanned_runs_are_refused(self):
        record = find(self.document, "poisson", "r0_silent", 3)
        cases = {
            "appears twice": dict(record, cost=1.0),
            "not a planned run": dict(record, episode=4),
            r"\('light', 'r0_silent', 3\) is not a planned run": dict(record, condition="light"),
            r"\('poisson', 'r2_magic', 3\) is not a planned run": dict(record, arm="r2_magic"),
        }
        for pattern, extra in cases.items():
            document = copy.deepcopy(self.document)
            document["records"].append(extra)
            with self.subTest(pattern=pattern):
                self.assertRefused(pattern, document)

    def test_runs_from_another_namespace_run_method_or_configuration_are_refused(self):
        other_method = study.digest(study.candidates("r0_silent")[1].describe())
        other_config = study.digest(study.config_to_dict(study.config_for("bursty")))
        for field, value in (("namespace", "calibration"), ("run_id", "run-2"), ("method_sha256", other_method),
                             ("config_sha256", other_config)):
            document = copy.deepcopy(self.document)
            find(document, "poisson", "r1_task", 2)[field] = value
            with self.subTest(field=field):
                self.assertRefused(f"run \\('poisson', 'r1_task', 2\\) has {field}", document)

    def test_a_success_without_a_finite_cost_is_refused(self):
        for value in (float("nan"), float("inf"), None, True):
            document = copy.deepcopy(self.document)
            find(document, "poisson", "r0_oracle", 0)["cost"] = value
            with self.subTest(cost=value):
                self.assertRefused("succeeded without a finite J", document)
        document = copy.deepcopy(self.document)
        find(document, "poisson", "r0_oracle", 0)["status"] = "skipped"
        self.assertRefused("has status 'skipped'", document)

    def test_a_failed_run_is_kept_and_marks_its_condition_incomplete(self):
        record = find(self.document, "poisson", "r0_filler", 3)
        for key in ("cost", "group_costs", "metrics", "counts", "ledger"):
            del record[key]
        record.update(status="failed", error="ValueError: boom")
        failed = self.check()
        self.assertEqual([(r["arm"], r["episode"]) for r in failed], [("r0_filler", 3)])
        result = study.analyze(self.document["records"], self.protocol)["conditions"]["poisson"]
        self.assertEqual((result["planned_episodes"], result["complete_episodes"], result["excluded_episodes"]),
                         (4, 3, [3]))
        self.assertEqual(result["failed_runs"], [{"arm": "r0_filler", "episode": 3, "error": "ValueError: boom"}])
        self.assertEqual(result["status"], "incomplete")
        # The interval over the complete episodes is shown, but no verdict can be read from it.
        self.assertEqual(result["contrasts"]["V_exclusive"]["n"], 3)
        self.assertEqual(set(result["verdicts"].values()), {"incomplete"})

    def test_too_few_complete_episodes_leave_no_interval_and_no_figure_panel(self):
        protocol = synthetic_protocol(2, conditions=("poisson", "bursty"))
        document = synthetic_episodes(protocol, self.sha)
        find(document, "bursty", "r1_quantized", 0).update(status="failed", error="RuntimeError: x")
        results = study.analyze(document["records"], protocol)
        self.assertEqual(results["conditions"]["bursty"]["status"], "incomplete")
        self.assertIsNone(results["conditions"]["bursty"]["contrasts"])
        self.assertEqual(results["conditions"]["poisson"]["status"], "complete")
        for figure in (study.contrast_figure(results), study.cost_figure(results)):
            self.assertIn("poisson", figure)
            self.assertNotIn("bursty", figure)

    def test_each_condition_is_checked_against_its_own_planned_episodes(self):
        protocol = synthetic_protocol(2, conditions=("poisson", "bursty"))
        protocol["episodes_per_condition"]["bursty"] = 3
        document = synthetic_episodes(protocol, self.sha)
        self.assertEqual(len(document["records"]), (2 + 3) * len(study.ARMS))
        self.assertEqual(study.check_episodes(protocol, self.sha, document), [])
        results = study.analyze(document["records"], protocol)["conditions"]
        self.assertEqual((results["poisson"]["planned_episodes"], results["bursty"]["planned_episodes"]), (2, 3))
        document["records"] = [r for r in document["records"] if (r["condition"], r["episode"]) != ("bursty", 2)]
        with self.assertRaisesRegex(study.IntegrityError, "10 planned runs are missing"):
            study.check_episodes(protocol, self.sha, document)

    def test_a_protocol_without_the_plan_fields_is_refused(self):
        del self.protocol["heldout"]
        self.assertRefused("lacks a field the plan needs")


class AnalyzeCommandTests(unittest.TestCase):
    """The analyze command: integrity problems exit with status 2 and write no result file."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.protocol_path, self.episodes_path = self.root / "protocol.json", self.root / "episodes.json"
        self.out = self.root / "results.json"
        self.protocol = synthetic_protocol(4)
        study.write_json(self.protocol_path, self.protocol)
        self.document = synthetic_episodes(self.protocol, study.sha256_file(self.protocol_path), review_cost)

    def tearDown(self):
        self.directory.cleanup()

    def store(self, document, manifest=True):
        study.write_json(self.episodes_path, document, records_key="records")
        if manifest:
            study.write_json(self.root / "manifest.json", {
                "episodes_sha256": study.sha256_file(self.episodes_path), "run_id": document["run_id"],
                "protocol_sha256": study.sha256_file(self.protocol_path)})

    def analyze(self, *extra):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = study.main(["analyze", "--protocol", str(self.protocol_path), "--episodes",
                                   str(self.episodes_path), "--out", str(self.out), *extra])
            except SystemExit as exit_:
                code = exit_.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_complete_episodes_give_results_with_denominators_and_fingerprints(self):
        self.store(self.document)
        code, stdout, _ = self.analyze()
        self.assertEqual(code, 0)
        results = study.read_json(self.out)
        entry = results["conditions"]["poisson"]
        self.assertEqual((entry["planned_episodes"], entry["complete_episodes"]), (4, 4))
        self.assertAlmostEqual(entry["contrasts"]["V_exclusive"]["mean"], 1.0)
        self.assertEqual(entry["verdicts"]["V_exclusive"], "undetermined")
        self.assertEqual(results["protocol_sha256"], study.sha256_file(self.protocol_path))
        self.assertEqual(results["episodes_sha256"], study.sha256_file(self.episodes_path))
        self.assertTrue(results["manifest_checked"])
        self.assertIn("poisson    4/4", stdout)

    def test_the_review_counterexamples_exit_without_a_result_file(self):
        missing = copy.deepcopy(self.document)
        missing["records"].remove(find(missing, "poisson", "r0_filler", 3))
        zeros = dict(copy.deepcopy(self.document), protocol_sha256="0" * 64)
        repeated = copy.deepcopy(self.document)
        repeated["records"].append(dict(find(repeated, "poisson", "r0_silent", 3)))
        for name, document, message in (("missing filler row", missing, "planned runs are missing"),
                                        ("zero protocol digest", zeros, "name protocol 0{64}"),
                                        ("repeated run", repeated, "appears twice")):
            with self.subTest(name):
                self.store(document)
                code, _, stderr = self.analyze()
                self.assertEqual(code, 2)
                self.assertRegex(stderr, message)
                self.assertFalse(self.out.exists())

    def test_the_manifest_binds_the_episodes_file(self):
        self.store(self.document)
        self.episodes_path.write_text(self.episodes_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
        code, _, stderr = self.analyze()
        self.assertEqual(code, 2)
        self.assertIn("not the one its manifest records", stderr)
        (self.root / "manifest.json").unlink()
        code, _, stderr = self.analyze()
        self.assertEqual(code, 2)
        self.assertIn("no manifest", stderr)
        self.assertFalse(self.out.exists())
        code, _, _ = self.analyze("--no-manifest")
        self.assertEqual(code, 0)
        self.assertFalse(study.read_json(self.out)["manifest_checked"])


class ExecutionTests(unittest.TestCase):
    def test_a_run_that_raises_is_kept_as_a_failed_run_with_its_identity(self):
        method = study.candidates("r0_silent")[0].describe()
        method["policy"]["low"] = "sideways"
        record = study._run(study.task(study.config_for("poisson"), "poisson", "heldout", 3, method,
                                       extra={"run_id": "r"}))
        self.assertEqual(record["status"], "failed")
        self.assertIn("ValueError", record["error"])
        self.assertNotIn("cost", record)
        self.assertEqual((record["condition"], record["namespace"], record["episode"], record["arm"], record["run_id"]),
                         ("poisson", "heldout", 3, "r0_silent", "r"))
        self.assertEqual(record["method_sha256"], study.digest(method))
        self.assertEqual(record["config_sha256"], study.digest(study.config_to_dict(study.config_for("poisson"))))
        with self.assertRaisesRegex(ValueError, "1 pilot runs failed; first poisson/r0_silent/episode 3"):
            study.require_ok([record], "pilot")

    def test_peak_memory_is_measured_in_megabytes(self):
        peak = study._peak_memory_mb()
        self.assertIsInstance(peak, float)
        self.assertGreater(peak, 5.0)
        self.assertLess(peak, 64 * 1024)

    def test_the_outcomes_digest_ignores_run_bookkeeping_and_order_but_not_results(self):
        records = synthetic_episodes(synthetic_protocol(2), "p")["records"]
        first = study.outcomes_digest(records)
        shuffled = [dict(r, wall_s=9.0, peak_memory_mb=1.0, run_id="other") for r in reversed(records)]
        self.assertEqual(study.outcomes_digest(shuffled), first)
        shuffled[0]["cost"] += 1e-12
        self.assertNotEqual(study.outcomes_digest(shuffled), first)

    def test_the_frozen_configuration_is_read_from_the_protocol(self):
        protocol = synthetic_protocol(conditions=tuple(study.CONDITIONS))
        for condition in study.CONDITIONS:
            config = study.config_from(protocol, condition)
            with self.subTest(condition=condition):
                self.assertEqual(config, study.config_for(condition))
                self.assertEqual(study.config_from_dict(json.loads(json.dumps(study.config_to_dict(config)))), config)
        short = synthetic_protocol(ticks=30, warmup_ticks=5)
        self.assertEqual(study.config_from(short, "poisson").ticks, 30)
        self.assertEqual(study.config_for("poisson").ticks, study.BASE.ticks)
        short["base_config"]["unknown_knob"] = 1
        with self.assertRaisesRegex(ValueError, "does not fit"):
            study.config_from(short, "poisson")

    def test_the_source_digest_follows_names_and_content_but_not_line_ends(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            (directory / "a.py").write_bytes(b"x = 1\ny = 2\n")
            first = study.source_digest(directory)
            (directory / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")
            self.assertEqual(study.source_digest(directory), first)
            (directory / "a.py").write_bytes(b"x = 1\ny = 3\n")
            self.assertNotEqual(study.source_digest(directory), first)
            (directory / "a.py").write_bytes(b"x = 1\ny = 2\n")
            (directory / "b.py").write_bytes(b"")
            self.assertNotEqual(study.source_digest(directory), first)
        self.assertRegex(study.source_digest(), "^[0-9a-f]{64}$")
        study.unchanged(study.source_digest())
        with self.assertRaisesRegex(ValueError, "changed while the runs were executing"):
            study.unchanged("0" * 64)

    def test_held_out_runs_use_the_frozen_configuration_and_pass_the_check(self):
        profile = ROOT / study.PROFILE_PATH
        protocol = synthetic_protocol(2, ticks=30, warmup_ticks=5)
        protocol["inputs"].update(source_sha256=study.source_digest(), profile_sha256=study.sha256_file(profile),
                                  profile_version="test")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            study.write_json(root / "protocol.json", protocol)
            arguments = ["--protocol", str(root / "protocol.json")]
            with contextlib.redirect_stdout(io.StringIO()):
                code = study.main(["heldout", *arguments, "--out", str(root / "heldout"), "--profile", str(profile),
                                   "--record", str(root / "record.json"), "--workers", "1", "--allow-uncommitted"])
            self.assertEqual(code, 0)
            self.assertEqual(study.read_json(root / "record.json"), study.read_json(root / "heldout" / "manifest.json"))
            document = study.read_json(root / "heldout" / "episodes.json")
            manifest = study.read_json(root / "heldout" / "manifest.json")
            self.assertEqual((manifest["runs"], manifest["failed_runs"]), (2 * len(study.ARMS), 0))
            self.assertEqual(manifest["episodes_sha256"], study.sha256_file(root / "heldout" / "episodes.json"))
            short = study.digest(study.config_to_dict(study.config_from(protocol, "poisson")))
            self.assertEqual({r["config_sha256"] for r in document["records"]}, {short})
            self.assertEqual(study.check_episodes(protocol, study.sha256_file(root / "protocol.json"), document), [])
            with contextlib.redirect_stdout(io.StringIO()):
                code = study.main(["analyze", *arguments, "--episodes", str(root / "heldout" / "episodes.json"),
                                   "--out", str(root / "results.json")])
            self.assertEqual(code, 0)
            results = study.read_json(root / "results.json")
            self.assertEqual(results["conditions"]["poisson"]["complete_episodes"], 2)
            self.assertEqual(results["outcomes_sha256"], manifest["outcomes_sha256"])
            # A rerun of the same protocol and code reproduces the outcomes exactly, though not the file bytes.
            with contextlib.redirect_stdout(io.StringIO()):
                study.main(["heldout", *arguments, "--out", str(root / "rerun"), "--profile", str(profile),
                            "--record", "", "--workers", "1", "--allow-uncommitted"])
            rerun = study.read_json(root / "rerun" / "manifest.json")
            self.assertEqual(rerun["outcomes_sha256"], manifest["outcomes_sha256"])
            self.assertNotEqual(rerun["run_id"], manifest["run_id"])
            # recheck reruns the same plan for comparison; with the same code nothing changes.
            with contextlib.redirect_stdout(io.StringIO()):
                code = study.main(["recheck", *arguments, "--episodes", str(root / "heldout" / "episodes.json"),
                                   "--profile", str(profile), "--out", str(root / "recheck"),
                                   "--summary", str(root / "comparison.json"), "--workers", "1"])
            self.assertEqual(code, 0)
            comparison = study.read_json(root / "comparison.json")
            self.assertEqual(comparison["rerun_outcomes_sha256"], comparison["original_outcomes_sha256"])
            self.assertEqual({e["changed_runs"] for e in comparison["runs_by_arm"].values()}, {0})
            v = comparison["conditions"]["poisson"]["contrasts"]["V_exclusive"]
            self.assertEqual(v["old"], v["new"])
            # The rerun is not the frozen run: analysis refuses it.
            rechecked = study.read_json(root / "recheck" / "episodes.json")
            with self.assertRaisesRegex(study.IntegrityError, "ran code"):
                study.check_episodes(protocol, study.sha256_file(root / "protocol.json"),
                                     dict(rechecked, source_sha256="e" * 64))
            # Code that is not the frozen code may not run held-out episodes.
            protocol["inputs"]["source_sha256"] = "f" * 64
            study.write_json(root / "protocol.json", protocol)
            with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as stop:
                study.main(["heldout", *arguments, "--out", str(root / "again"), "--profile", str(profile),
                            "--record", "", "--workers", "1", "--allow-uncommitted"])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("code differs from the code the protocol froze", stderr.getvalue())


class CorrectionTests(unittest.TestCase):
    """Comparing a corrected implementation with the frozen record, run by run and candidate by candidate."""

    def test_run_by_run_differences_and_refusal_of_a_different_plan(self):
        old = synthetic_episodes(synthetic_protocol(3), "p")["records"]
        new = copy.deepcopy(old)
        find({"records": new}, "poisson", "r1_task", 2)["cost"] += 0.25
        find({"records": new}, "poisson", "r1_task", 2)["counts"]["refine_dropped"] = 2
        runs = study.compare_records(old, new)
        self.assertEqual(runs["poisson/r1_task"]["changed_runs"], 1)
        self.assertAlmostEqual(runs["poisson/r1_task"]["mean_delta_J"], 0.25 / 3)
        self.assertEqual(runs["poisson/r1_task"]["count_changes"], {"refine_dropped": 2})
        self.assertEqual({k: v["changed_runs"] for k, v in runs.items() if k != "poisson/r1_task"},
                         {k: 0 for k in runs if k != "poisson/r1_task"})
        with self.assertRaisesRegex(study.IntegrityError, "exactly the stored runs"):
            study.compare_records(old, new[:-1])

    def test_always_precise_names_the_rules_that_never_take_another_path(self):
        for arm in study.ARMS:
            options = study.candidates(arm)
            with self.subTest(arm=arm):
                self.assertTrue(study.always_precise(options[0].describe()))
                self.assertFalse(study.always_precise(options[-1].describe()))
        quantized = [study.always_precise(m.describe()) for m in study.candidates("r0_quantized")]
        self.assertEqual(quantized, [k == 0 for _ in study.QUANTIZER_SETS for k in range(4)])

    def test_the_tuning_comparison_reports_choices_costs_and_rankings(self):
        def tuning(shift):
            arms = {}
            for arm in ("r1_silent",):
                candidates = [{"method": m.describe(), "mean_cost": 1.0 + 0.1 * i + (shift if i == 3 else 0.0)}
                              for i, m in enumerate(study.candidates(arm))]
                best = min(range(len(candidates)), key=lambda i: (candidates[i]["mean_cost"], i))
                arms[arm] = {"chosen": best, "method": candidates[best]["method"], "candidates": candidates}
            return {"conditions": {"slow_cpu": arms}}

        row = study.compare_tuning(tuning(0.0), tuning(-0.35))["slow_cpu/r1_silent"]
        self.assertEqual(row["chosen"], {"old": 0, "new": 3})
        self.assertEqual(row["chosen_always_precise"], {"old": True, "new": False})
        self.assertEqual(row["candidates_changed"], 1)
        self.assertTrue(row["ranking_changed"])
        self.assertAlmostEqual(row["best_other"]["old"]["gap"], 0.1)
        self.assertAlmostEqual(row["best_other"]["new"]["gap"], -0.05)
        self.assertFalse(study.compare_tuning(tuning(0.0), tuning(0.0))["slow_cpu/r1_silent"]["ranking_changed"])


class FreezeTests(unittest.TestCase):
    def test_freezing_plans_each_condition_from_the_pilot_spread_and_records_the_code(self):
        profile = ROOT / study.PROFILE_PATH
        tuning = {"conditions": {c: {arm: {"method": study.candidates(arm)[0].describe()} for arm in study.ARMS}
                                 for c in study.CONDITIONS}}
        spread = {c: 0.001 for c in study.CONDITIONS} | {"bursty": 0.1}

        def summary(condition):
            means = {arm: 1.0 for arm in study.ARMS} | {"r0_silent": 0.9}
            contrasts = {name: {"mean": 0.0, "sd": spread[condition] if name != "interaction" else 0.0}
                         for name in ("V_exclusive", "V_progressive", "interaction")}
            return {"arm_means": means, "contrasts": contrasts}

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            study.write_json(root / "tuning.json", tuning)
            study.write_json(root / "pilot.json", {
                "tuning_sha256": study.sha256_file(root / "tuning.json"), "per_episode_arm_wall_s": 2.0,
                "peak_worker_memory_mb": 60.0, "summary": {c: summary(c) for c in study.CONDITIONS}})
            arguments = ["freeze", "--tuning", str(root / "tuning.json"), "--pilot", str(root / "pilot.json"),
                         "--profile", str(profile), "--out", str(root / "protocol.json"),
                         "--document", str(root / "protocol.md"), "--workers", "8", "--allow-uncommitted"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(study.main(arguments), 0)
            protocol = study.read_json(root / "protocol.json")
            n = stats.episodes_for_half_width(0.1, study.DELTA_J / 2)
            self.assertEqual(protocol["episodes_per_condition"], {c: 30 for c in study.CONDITIONS} | {"bursty": n})
            self.assertEqual(protocol["resources"]["heldout_runs"], (5 * 30 + n) * len(study.ARMS))
            self.assertEqual(protocol["primary"]["allowed_off"]["poisson"],
                             {"exclusive": "r0_silent", "progressive": "r1_silent"})
            self.assertEqual(protocol["inputs"]["source_sha256"], study.source_digest())
            self.assertEqual(protocol["inputs"]["profile_sha256"], study.sha256_file(profile))
            self.assertEqual(study.config_from(protocol, "slow_cpu"), study.config_for("slow_cpu"))
            self.assertEqual(len(study.planned_runs(protocol)), protocol["resources"]["heldout_runs"])
            self.assertIn(f"| bursty | bursty | 0.35 | 1 | {n}（第 0 至 {n - 1} 回合） |",
                          (root / "protocol.md").read_text(encoding="utf-8"))
            # A pilot that ran other tuned settings cannot be frozen with this tuning.
            study.write_json(root / "tuning.json", dict(tuning, note="changed"))
            with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
                study.main(arguments)
            self.assertIn("other tuned settings", stderr.getvalue())


class ArtefactTests(unittest.TestCase):
    def results(self):
        protocol = synthetic_protocol(4, conditions=("bursty",))
        records = synthetic_episodes(protocol, "p", lambda c, arm, episode: 1.0 + 0.01 * episode, feedback=0)["records"]
        return study.analyze(records, protocol)

    def test_figures_are_well_formed_svg_with_a_hover_title_per_mark(self):
        import xml.etree.ElementTree as ElementTree
        from autonomy_lab import svgplot

        for figure, marks in ((study.contrast_figure(self.results()), len(study.CONTRAST_ROWS)),
                              (study.cost_figure(self.results()), 4)):
            root = ElementTree.fromstring(figure)
            self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
            titles = root.findall(".//{http://www.w3.org/2000/svg}title")
            self.assertGreaterEqual(len(titles), marks + 1)
        self.assertEqual(svgplot.nice_ticks(-0.05, 0.05, 4), [-0.05, -0.025, 0.0, 0.025, 0.05])
        self.assertEqual(svgplot.nice_ticks(0, 9, 3), [0, 5])

    def test_the_tables_render_every_condition_contrast_and_denominator(self):
        results = self.results()
        text = study.results_tables(results)
        self.assertIn("| bursty | 4/4 | 1.0150 ± ", text)
        self.assertIn("±δ_J 内等效", text)
        for _, label in study.CONTRASTS_ZH[3:]:
            self.assertIn(f"| {label} | +0.0000 ± 0.0000 |", text)
        self.assertIn("| bursty | r0_quantized | 1.000 |", text)
        protocol = synthetic_protocol(2, conditions=("poisson",))
        document = synthetic_episodes(protocol, "p")
        find(document, "poisson", "r0_task", 1).update(status="failed", error="x")
        text = study.results_tables(study.analyze(document["records"], protocol))
        self.assertIn("| poisson | 1/2 | 不完整 |", text)

    def test_the_tables_command_survives_a_console_that_cannot_print_them(self):
        # Review of 4b8ad62: on a GBK console, printing U+2212 failed after the file had been written.
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            study.write_json(root / "results.json", self.results())
            console = io.TextIOWrapper(io.BytesIO(), encoding="gbk")
            with contextlib.redirect_stdout(console):
                written = study.main(["tables", "--results", str(root / "results.json"), "--out", str(root / "t.md")])
                streamed = study.main(["tables", "--results", str(root / "results.json"), "--out", "-"])
            console.flush()
            text = (root / "t.md").read_text(encoding="utf-8")
            self.assertEqual((written, streamed), (0, 0))
            self.assertIn("−", text)
            self.assertIn(text.encode("utf-8"), console.buffer.getvalue())

    def test_the_trace_window_follows_the_frame_delivered_latest_in_the_second_arm(self):
        def trace(delays):
            rows = [{"group": 0, "frame": k, "sample_us": 10_000 * k + 1_000, "action": "precise",
                     "published": [(10_000 * k + 2_000, "precise")],
                     "delivered": [10_000 * k + 3_000 + delays.get(k, 0), "precise"]} for k in range(5)]
            rows += [{"group": 0, "tick": k, "t_us": 10_000 * k, "e_p": 0.1 * k, "e_v": 2.0, "u": 50.0 * k,
                      "latest_sample_us": 10_000 * k - 9_000} for k in range(8)]
            frames = [{"id": f"t{k}.data", "kind": "data", "source": "leader0", "receivers": ["follower0"],
                       "start_us": 10_000 * k + 2_500 + delays.get(k, 0), "end_us": 10_000 * k + 3_000 + delays.get(k, 0),
                       "delivered_us": 10_000 * k + 3_000, "wire_symbol": None, "path": "precise"} for k in range(5)]
            return {"rows": rows, "frames": frames, "transactions": []}

        traces = {"r0_silent": {"cost": 1.0, "trace": trace({})},
                  "r0_filler": {"cost": 1.1, "trace": trace({2: 700, 3: 200})}}
        extract = study.trace_window(traces)
        self.assertEqual((extract["frame"], extract["delivery_gap_us"]), (2, 700))
        self.assertEqual(extract["window_us"], [21_000 - 5_000, 23_700 + 20_000])
        for arm in traces:
            self.assertEqual([r["frame"] for r in extract["arms"][arm]["sensing_frames"]], [2, 3, 4])
        self.assertEqual(extract["order"], ["r0_silent", "r0_filler"])
        # A JSON file sorts the keys, which must not swap the reference arm and the compared arm.
        stored = json.loads(json.dumps({"condition": "bursty", "episode": 0, **extract}, sort_keys=True))
        self.assertEqual(list(stored["arms"]), ["r0_filler", "r0_silent"])
        figure = study.trace_figure(stored, "trace")
        self.assertIn("delivered 700 us later with r0_filler than with r0_silent", figure)
        self.assertLess(figure.index("channel, r0_silent"), figure.index("channel, r0_filler"))
        row = {"e_p": 5.0, "e_v": 10.0, "u": 250.0}
        self.assertAlmostEqual(study.stage_cost(row, extract["tolerances"]), 0.25 + 0.25 + 0.25)
        self.assertIn("tick at 30 ms: newest sample used 21 ms, 9 ms old; stage cost 0.10 (e_p 0.30 mm, e_v 2.0 mm/s, "
                      "u 150 mm/s2)", figure)
        import xml.etree.ElementTree as ElementTree
        ElementTree.fromstring(figure)


class ProtocolDocumentTests(unittest.TestCase):
    def test_the_protocol_document_renders_every_arm_condition_and_input(self):
        arms = {c: {arm: study.candidates(arm)[0].describe() for arm in study.ARMS} for c in study.CONDITIONS}
        protocol = {
            "frozen_at_utc": "2026-12-07T00:00:00Z", "conditions": study.CONDITIONS, "arms": arms,
            "base_config": study.config_to_dict(study.BASE),
            "primary": {"allowed_off": {c: {"exclusive": "r0_silent", "progressive": "r1_silent"}
                                        for c in study.CONDITIONS}},
            "metric": {"tol_position_mm": 10.0, "tol_speed_mm_s": 20.0, "control_ref_mm_s2": 500.0,
                       "warmup_ticks": 50, "delta_J": 0.05, "delta_J_basis": "basis."},
            "interval": "t", "episodes_per_condition": {c: 30 for c in study.CONDITIONS} | {"bursty": 400},
            "episodes_basis": "pilot.",
            "failures": {"group_failure": "a", "episode_failure": "b", "timeout": "c"}, "integrity": "checked",
            "heldout": {"namespace": "heldout", "first_episode": 0, "fidelity": "replay"},
            "namespaces": {"tuning": "t", "pilot": "p", "heldout": "h"}, "seed_derivation": "sha",
            "inputs": {"profile_version": "v", "profile_sha256": "x", "tuning_sha256": "y", "pilot_sha256": "z",
                       "source_sha256": "s", "source_commit": "abc"},
            "resources": {"workers": 8, "memory_limit_mb": 4096, "pilot_per_episode_arm_wall_s": 1.0,
                          "pilot_peak_worker_memory_mb": 90.0, "heldout_runs": 5500, "heldout_wall_estimate_s": 690.0},
            "fidelity": {"batch": "replay", "validation": "image"},
        }
        text = study.protocol_markdown(protocol, "studies/study_001/protocol.json")
        for condition in study.CONDITIONS:
            # One row per arm, plus the allowed-off choice row.
            self.assertEqual(text.count(f"| {condition} | r"), len(study.ARMS) + 1)
        self.assertIn("always precise; dark images always precise", text)
        self.assertIn("[250, 1000, 4000] us, broadcast; always precise", text)
        self.assertIn("follow the recommendation; always precise", text)
        self.assertIn("| light | poisson | 0.1 | 1 | 30（第 0 至 29 回合） |", text)
        self.assertIn("| bursty | bursty | 0.35 | 1 | 400（第 0 至 399 回合） |", text)
        self.assertIn("完整性：checked。", text)
        self.assertIn("留出共 5500 次运行，预计墙钟约 12 分钟", text)


if __name__ == "__main__":
    unittest.main()
