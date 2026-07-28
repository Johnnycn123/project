"""STUDY-004's families, held-out plan, record checks, chunked runs and information isolation."""

from __future__ import annotations

import random
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from autonomy_lab import contrast_model as cm
from autonomy_lab import ladder_profile as lp
from autonomy_lab import study3 as s3
from autonomy_lab import study4 as s4
from autonomy_lab import study4_analysis as a4
from autonomy_lab import study4_cli
from autonomy_lab import study4_family as f4
from autonomy_lab.enumeration import Action
from autonomy_lab.fleet import Method, make_scenario, run_episode
from autonomy_lab.study import config_to_dict, digest, method_from_dict, sha256_file, write_json

PROFILE = s3.load_profile(s3.PROFILE_PATH)


def synthetic_train(seed: int = 0) -> dict:
    """A training document of recorded decisions and contrasts in which the fast path helps under short grant
    delays with symbol 0 and hurts otherwise."""
    draw = random.Random(seed)
    cells = {}
    for cell in f4.CELLS:
        actions, info = f4.cell_parts(cell)
        options = s3.ACTION_SETS[actions]
        decisions, rows = [], []
        for e in range(6):
            for i in range(30):
                group, tick = i % 3, 60 + i
                delay = draw.choice([200, 400, 900, 2500])
                symbol = draw.randrange(3) if info in ("quantized", "free", "null") else None
                feedback = None if symbol is None else (0 if info == "null" else symbol, 9000, 9100)
                view = {"grant_delays_us": [delay] * 8, "feedback": feedback, "cpu_backlog_us": draw.choice([0, 500]),
                        "outstanding": draw.random() < 0.3, "data_started": False, "held": False,
                        "last_grant_us": 8000, "last_ack_us": draw.choice([7000, 4000])}
                decision = {"episode": e, "group": group, "tick": tick, "sample_us": 10_000, "dark": False,
                            "skipped": False, "bin": "normal-clean", "view": view}
                decisions.append(decision)
                for alternative in options[1:]:
                    good = delay < 500 and (symbol in (None, 0))
                    rows.append({"episode": e, "group": group, "tick": tick, "alternative": alternative,
                                 "key": s3.decision_key(decision, info),
                                 "D": (-0.5 if good else 0.6) + draw.gauss(0, 0.3)})
        cells[cell] = {"base": "precise", "decisions": decisions, "rows": rows,
                       "ranking": s3.rank_cell(cell, "precise", rows)}
    return {"cells": cells}


class FamilyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = synthetic_train()
        cls.built = f4.build_families(cls.train, [2232, 6736])

    def test_families_have_no_two_candidates_of_the_same_behaviour(self):
        for cell, family in self.built["families"].items():
            views = f4.training_views(self.train, f4.cell_parts(cell)[0])
            signatures = [f4.signature(c["method"], views) for c in family["candidates"]]
            self.assertEqual(len(set(signatures)), len(signatures), cell)
            self.assertLessEqual(family["distinct"], f4.BUDGET["candidates"])
            self.assertEqual([c["index"] for c in family["candidates"]], list(range(family["distinct"])))
            for entry in family["duplicates"]:
                self.assertIn("duplicate_of", entry)

    def test_shared_rules_are_identical_across_an_action_sets_cells_and_read_no_symbol(self):
        for actions in s3.ACTION_SETS:
            shared = {}
            for info in f4.INFOS:
                family = self.built["families"][f"{actions}-{info}"]
                shared[info] = [c["method"]["policy"] for c in family["candidates"]
                                if c["kind"] in ("anchor", "shared_old", "shared_new")]
            self.assertTrue(all(p == shared["silent"] for p in shared.values()))
            for policy in shared["silent"]:
                self.assertNotEqual(policy.get("split"), "symbol")

    def test_only_the_symbol_cells_own_rules_read_the_symbol(self):
        for cell, family in self.built["families"].items():
            info = f4.cell_parts(cell)[1]
            reads = any(c["method"]["policy"].get("split") == "symbol" for c in family["candidates"])
            self.assertEqual(reads, info in ("quantized", "free"), cell)

    def test_new_rules_tell_apart_histories_of_one_coarse_key_and_follow_the_symbol(self):
        family = self.built["families"]["exclusive-quantized"]
        views = f4.training_views(self.train, "exclusive")
        found = {"history": False, "symbol": False}
        for candidate in family["candidates"]:
            if candidate["kind"] == "own_new":
                ability = f4.capability(candidate["method"], views)
                found["history"] |= ability["history"]
                found["symbol"] |= ability["symbol"]
                if ability["history"]:
                    example = ability["history_example"]
                    self.assertNotEqual(example["actions"][0], example["actions"][1])
        self.assertEqual(found, {"history": True, "symbol": True})

    def test_the_held_out_plan_runs_both_families_whole_and_m_on_the_quantized_winner(self):
        select = {"conditions": {"main": {"condition": {"thresholds_us": [2232, 6736]}, "cells": {}}}}
        for cell, family in self.built["families"].items():
            candidates = [dict(c, mean_J=1.0 + 0.01 * c["index"]) for c in family["candidates"]]
            select["conditions"]["main"]["cells"][cell] = {"candidates": candidates, "selected": len(candidates) - 1}
        arms = f4.arm_plan(select)
        for actions in s3.ACTION_SETS:
            silent, paid, a0, b0 = f4.family_costs({}, arms, "main", actions)
            self.assertEqual(len(silent), self.built["families"][f"{actions}-silent"]["distinct"])
            self.assertEqual(len(paid), self.built["families"][f"{actions}-quantized"]["distinct"])
            m = arms[f"main/{actions}-constant"]["method"]
            self.assertEqual(m["feedback"], "constant")
            self.assertEqual(m["policy"], arms[b0]["method"]["policy"])
            self.assertTrue(arms[f"main/{actions}-oracle"]["method"]["oracle"])


class IsolationTests(unittest.TestCase):
    def test_a_symbol_rule_acts_alike_on_equal_views_whatever_the_hidden_queue(self):
        """Two scenarios differ only by background traffic the leaders cannot see until it changes what reaches
        them. Wherever a decision's view and history log match, the linear symbol rule takes the same action;
        before the first difference reaches a leader the hidden backlog differs while its decisions do not."""
        c = s4.condition("main")
        config = replace(c["config"], ticks=120)
        policy = cm.rule("precise", {"fast": {"intercept": 0.2, "weights": {"symbol:0": -0.5, "symbol:none": -0.4}}},
                         {"history_cuts": (), "split": "symbol", "interactions": ()}, 0.0)
        method = Method("q", False, "quantized", policy, tuple(c["thresholds_us"]))
        base = make_scenario(config, "test-study004-isolation", c["name"], 0)
        extra = tuple(sorted(base.background + ((600_000, 300, "bg9"),)))
        a = run_episode(config, base, method, PROFILE, record=True)
        b = run_episode(config, replace(base, background=extra), method, PROFILE, record=True)
        same_view = hidden_differs = 0
        for x, y in zip(a.decisions, b.decisions):
            self.assertEqual((x["group"], x["tick"]), (y["group"], y["tick"]))
            if x["skipped"] or y["skipped"]:
                continue
            if x["history"]["digest"] == y["history"]["digest"] and x["view"] == y["view"]:
                same_view += 1
                self.assertEqual(x["action"], y["action"])
                hidden_differs += x["backlog"] != y["backlog"]
        self.assertGreater(same_view, 0)
        self.assertGreater(hidden_differs, 0)


class RecordTests(unittest.TestCase):
    """The analysis refuses another protocol's runs, duplicates, gaps, other methods and non-finite costs, and two
    worker counts or an interrupted chunked run give the same records."""

    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix="study004-"))
        c = s4.condition("main")
        config = config_to_dict(replace(c["config"], ticks=70))
        precise = s4.fixed_method("main/x/00", False, "silent", "precise")
        fast = s4.fixed_method("main/x/01", False, "silent", "fast")
        self.protocol = {"conditions": {"main": {"name": c["name"], "config": config}},
                         "arms": {"main/x/00": {"role": "main", "method": precise, "winner": True, "family": "A",
                                                "kind": "anchor"},
                                  "main/x/01": {"role": "main", "method": fast, "winner": False, "family": "A",
                                                "kind": "anchor"}},
                         "arm_order": ["main/x/00", "main/x/01"],
                         "heldout": {"namespace": "test-study004-records", "episodes": [0, 3], "chunk_episodes": 2},
                         "inputs": {"run_sha256": s4.run_digest(), "files": {}}}
        self.path = self.directory / "protocol.json"
        write_json(self.path, self.protocol)
        self.sha = sha256_file(self.path)

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def run_once(self, workers: int, name: str) -> dict:
        out = self.directory / name
        manifest = f4.run_heldout(self.protocol, self.sha, workers, out, out / "chunks")
        return manifest

    def test_worker_counts_and_resumed_chunks_give_the_same_records(self):
        one = self.run_once(1, "one")
        two = self.run_once(2, "two")
        self.assertEqual(one["files"]["main"]["outcomes_sha256"], two["files"]["main"]["outcomes_sha256"])
        # An interrupted run: drop the last chunk and resume.
        (self.directory / "two" / "chunks" / "heldout-0002.json.gz").unlink()
        resumed = self.run_once(2, "two")
        self.assertEqual(resumed["files"]["main"]["outcomes_sha256"], one["files"]["main"]["outcomes_sha256"])
        records = a4.load_records(self.protocol, self.sha, self.directory / "one")
        self.assertEqual(sorted(records["main/x/00"]), [0, 1, 2])

    def _tamper(self, change) -> None:
        self.run_once(1, "one")
        path = self.directory / "one" / "heldout-main.json.gz"
        document = lp.read_gz(path)
        change(document)
        content = lp.write_gz(path, document)
        manifest_path = self.directory / "one" / "heldout-manifest.json"
        manifest = __import__("json").loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"]["main"]["file_sha256"] = sha256_file(path)
        manifest["files"]["main"]["content_sha256"] = content
        write_json(manifest_path, manifest)
        with self.assertRaises(a4.IntegrityError):
            a4.load_records(self.protocol, self.sha, self.directory / "one")

    def test_a_duplicate_episode_is_refused(self):
        self._tamper(lambda d: d["arms"]["main/x/01"].append(dict(d["arms"]["main/x/01"][0])))

    def test_a_missing_episode_is_refused(self):
        self._tamper(lambda d: d["arms"]["main/x/01"].pop())

    def test_a_non_finite_cost_is_refused(self):
        self._tamper(lambda d: d["arms"]["main/x/00"][1].update(cost=float("nan")))

    def test_another_method_is_refused(self):
        self._tamper(lambda d: d["arms"]["main/x/00"][0].update(method_sha256=digest({"other": 1})))

    def test_an_unplanned_arm_is_refused(self):
        self._tamper(lambda d: d["arms"].update({"main/x/99": d["arms"]["main/x/00"]}))

    def test_another_protocols_runs_are_refused(self):
        self.run_once(1, "one")
        with self.assertRaises(a4.IntegrityError):
            a4.load_records(self.protocol, "0" * 64, self.directory / "one")

    def test_manifest_cannot_borrow_a_missing_file_or_relabel_another_run(self):
        manifest = self.run_once(1, "one")
        copy = self.directory / "copy"
        copy.mkdir()
        dest = copy / "heldout-manifest.json"
        write_json(dest, manifest)
        with self.assertRaises(a4.IntegrityError):
            a4.load_records(self.protocol, self.sha, copy)
        shutil.copyfile(manifest["files"]["main"]["path"], copy / "heldout-main.json.gz")
        self.assertEqual(len(a4.load_records(self.protocol, self.sha, copy)), 2)
        for key, value in (("label", "horizon"), ("namespace", "wrong"), ("ticks", 440),
                           ("episodes", [0, 2]), ("runs", 5), ("failed_runs", 1)):
            with self.subTest(key=key), self.assertRaises(a4.IntegrityError):
                write_json(dest, {**manifest, key: value})
                a4.load_records(self.protocol, self.sha, copy)
        manifest["files"]["main"]["content_sha256"] = "0" * 64
        write_json(dest, manifest)
        with self.assertRaises(a4.IntegrityError):
            a4.load_records(self.protocol, self.sha, copy)

    def test_rehashed_wrong_namespace_or_horizon_is_refused(self):
        self._tamper(lambda d: d.update(namespace="another-probe"))
        self._tamper(lambda d: d.update(ticks=440))
        self._tamper(lambda d: d.update(label="horizon"))

    def test_finite_substitution_still_needs_the_outcome_digest(self):
        self._tamper(lambda d: d["arms"]["main/x/01"][0].update(cost=8.0))

    def test_cli_refuses_unbound_analysis_inputs_before_writing(self):
        target = self.directory / "unwritten"
        for module, field, command in ((s4, "ANTECEDENT_PATH", "figures"), (f4, "SELECT_PATH", "tables"),
                                       (s4, "PROFILE_PATH", "replay"), (s4, "PREDICT_PATH", "replay-antecedent")):
            with self.subTest(command=command), patch.object(module, field, self.path):
                self.assertEqual(study4_cli.main([command, "--out", str(target)]), 2)
                self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()


class AnalysisTests(unittest.TestCase):
    """The analysis arithmetic on synthetic records: the decomposition adds up, the M = Q identity is read only
    where the quantized winner ignores the symbol, and the readings are the frozen ones."""

    def test_the_decomposition_identity_and_interaction_on_synthetic_records(self):
        draw = random.Random(8)
        episodes = list(range(12))
        protocol = {"inference": {"delta_J": 0.05, "bounds": {"alpha": 0.05, "bootstrap": {"resamples": 400,
                                                                                            "seed": ["t"]}},
                                  "simultaneous": {"alpha": 0.05}, "calibrated": {"level": 1 - 0.05 / 3}},
                    "heldout": {"episodes": [0, 12]}, "inputs": {"run_sha256": "x"},
                    "conditions": {"main": {"name": "c"}}, "families": {}, "arms": {}}
        records = {}

        def record(cost):
            return {"cost": cost, "group_costs": [cost] * 3, "metrics": {}, "ledger": {"feedback": 5},
                    "counts": {"missed_ticks": 1}, "diagnostics": {"counts": {}}}

        for actions, symbol in (("exclusive", False), ("progressive", True)):
            names = {k: f"main/{actions}/{k}" for k in ("a0", "a1", "b0", "b1", "N", "M", "F", "oracle")}
            for key, name in names.items():
                kind = "anchor" if key in ("a0", "b0") else "own_new"
                policy = {"kind": "linear", "split": "symbol" if symbol and key == "b0" else ""}
                protocol["arms"][name] = {"kind": kind, "selection_mean_J": 1.0 + 0.01 * len(key),
                                          "method": {"policy": policy}}
                base = [1.0 + draw.random() for _ in episodes]
                records[name] = {e: record(base[e]) for e in episodes}
            if not symbol:
                records[names["M"]] = {e: dict(records[names["b0"]][e]) for e in episodes}
            protocol["families"][f"main/{actions}"] = {"A": [names["a0"], names["a1"]], "B": [names["b0"], names["b1"]],
                                                       "a0": names["a0"], "b0": names["b0"], "N": names["N"],
                                                       "M": names["M"], "F": names["F"], "oracle": names["oracle"]}
        antecedent = {"conditions": {"main": {"antecedent": "not covered", "parts": {}}}}
        results = a4.analyze(protocol, "sha", records, antecedent)
        exclusive, progressive = results["families"]["main/exclusive"], results["families"]["main/progressive"]
        self.assertLess(exclusive["decomposition_residual"], 1e-12)
        self.assertEqual(exclusive["identity"], {"applies": True, "identical": 12, "episodes": 12, "holds": True})
        self.assertFalse(progressive["identity"]["applies"])
        self.assertIsNone(progressive["identity"]["holds"])
        v = lambda f: [records[f["a0"]][e]["cost"] - records[f["b0"]][e]["cost"] for e in episodes]
        i = [x - y for x, y in zip(v(exclusive), v(progressive))]
        self.assertAlmostEqual(results["conditions"]["main"]["I"]["nominal"]["mean"], sum(i) / len(i), places=12)
        self.assertTrue(results["conditions"]["main"]["h2"].startswith("not judged"))
        for f in (exclusive, progressive):
            joint = f["bounds"]["joint"]
            self.assertLessEqual(joint["E_L"]["mean"], joint["E_U"]["mean"])
            self.assertIn(joint["reading"], a4.READING_ZH)
