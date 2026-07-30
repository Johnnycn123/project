"""STUDY-005's families, caches, chunked runs, record bundles, the primary statistic and the opportunity worlds."""

from __future__ import annotations

import json
import random
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from autonomy_lab import ladder_profile as lp
from autonomy_lab import study3 as s3
from autonomy_lab import study5 as s5
from autonomy_lab import study5_analysis as a5
from autonomy_lab import study5_run as r5
from autonomy_lab.fleet import calendar_uniform, make_scenario, run_episode
from autonomy_lab.study import config_to_dict, digest, method_from_dict, sha256_file, write_json

PROFILE = s3.load_profile(s3.PROFILE_PATH)
C = s5.condition("x4")
SMALL = config_to_dict(replace(C["config"], ticks=70))


def synthetic_train(seed: int = 0) -> dict:
    draw = random.Random(seed)
    cells = {}
    for cell in s5.cells():
        kind, budget = s5.cell_parts(cell)
        decisions, rows = [], []
        for e in range(5):
            for i in range(30):
                group, tick = i % 3, 60 + i
                delay = draw.choice([200, 400, 900, 2500])
                symbol = None if kind == "S" else (0 if kind == "N" else draw.randrange(3))
                age = draw.choice([500, 3000, 30_000])
                feedback = None if symbol is None or draw.random() < 0.1 else (symbol, 10_000 - age - 100, 10_000 - age)
                view = {"grant_delays_us": [delay] * 8, "feedback": feedback, "cpu_backlog_us": 0,
                        "outstanding": draw.random() < 0.3, "data_started": False, "held": False,
                        "last_grant_us": 8000, "last_ack_us": draw.choice([7000, 4000])}
                decision = {"episode": e, "group": group, "tick": tick, "sample_us": 10_000, "dark": False,
                            "skipped": False, "bin": "normal-clean", "view": view}
                decisions.append(decision)
                for alternative in ("fast", "progressive"):
                    fresh = feedback is not None and age < 1100
                    good = delay < 500 and (kind == "S" or fresh and feedback[0] == 0)
                    rows.append({"episode": e, "group": group, "tick": tick, "alternative": alternative,
                                 "key": s3.decision_key(decision, s5.INFO[kind]),
                                 "D": (-0.5 if good else 0.6) + draw.gauss(0, 0.3)})
        cells[cell] = {"base": "precise", "decisions": decisions, "rows": rows,
                       "ranking": s3.rank_cell(f"progressive-{s5.INFO[kind]}", "precise", rows)}
    return {"cells": cells, "thresholds_us": C["thresholds_us"]}


class FamilyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = synthetic_train()
        cls.built = s5.build_families(cls.train)

    def test_quotas_without_duplicates(self):
        views = s5.views_of(self.train)
        for cell, family in self.built["families"].items():
            signatures = [s5.signature(c["method"], views) for c in family["candidates"]]
            self.assertEqual(len(set(signatures)), len(signatures), cell)
            self.assertLessEqual(family["distinct"], s5.quota(cell))
            self.assertEqual(family["quota"], 12 if s5.cell_parts(cell)[1] in s5.INTERMEDIATE else 48)

    def test_shared_rules_are_common_and_the_new_method_only_serves_broadcast_cells(self):
        shared = {cell: [c["method"]["policy"] for c in f["candidates"] if c["kind"] in ("anchor", "shared_old",
                                                                                        "shared_regression")]
                  for cell, f in self.built["families"].items()}
        first = shared["S"]
        self.assertTrue(all(p == first for p in shared.values()))
        for cell, family in self.built["families"].items():
            offered = {c["kind"] for c in family["candidates"]} | {d["kind"] for d in family["duplicates"]}
            self.assertEqual("own_new" in offered, cell != "S", cell)

    def test_every_cell_runs_its_own_calendar(self):
        for cell, family in self.built["families"].items():
            kind, budget = s5.cell_parts(cell)
            for candidate in family["candidates"]:
                method = method_from_dict(candidate["method"])
                self.assertEqual(method.calendar, () if kind == "S" else ("bernoulli", s5.p_value(budget)))
                self.assertEqual(method.feedback, s5.KIND[kind])


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix="study005-"))

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def tasks(self, **change):
        method = s5.cell_method("Q1/2", s5.anchor("precise"), C["thresholds_us"])
        base = {"config": SMALL, "namespace": "test-study005-cache", "method": method}
        base.update(change)
        return [s5.task(["a", e], base["config"], base["namespace"], C["name"], e, base["method"]) for e in range(2)]

    def test_a_cache_is_never_reused_across_a_changed_configuration(self):
        key = s5.cache_key(self.tasks(), "code")
        other_method = s5.cell_method("Q1/4", s5.anchor("precise"), C["thresholds_us"])
        for changed in (s5.cache_key(self.tasks(config={**SMALL, "ticks": 71}), "code"),
                        s5.cache_key(self.tasks(namespace="test-study005-other"), "code"),
                        s5.cache_key(self.tasks(method=other_method), "code"),
                        s5.cache_key(self.tasks(), "other code"),
                        s5.cache_key(self.tasks(), "code", extra="another protocol")):
            self.assertNotEqual(changed, key)
        path = self.directory / "batch.json.gz"
        first = s5.cached_pool(path, self.tasks(), 1, s5.run_digest())
        lp.write_gz(path, {"cache_key": s5.cache_key(self.tasks(), s5.run_digest()),
                           "results": [dict(r, cost=-1.0) for r in first]})
        self.assertEqual(s5.cached_pool(path, self.tasks(), 1, s5.run_digest())[0]["cost"], -1.0)   # same key: reused
        rerun = s5.cached_pool(path, self.tasks(config={**SMALL, "ticks": 71}), 1, s5.run_digest())
        self.assertNotEqual(rerun[0]["cost"], -1.0)                                               # new key: run again

    def test_worker_counts_and_a_resumed_chunk_give_the_same_runs(self):
        chunks = [[0, 1], [2]]
        make = lambda part: [t for t in self.tasks() if False] + [
            s5.task(["a", e], SMALL, "test-study005-chunks", C["name"], e,
                    s5.cell_method("Q1/2", s5.anchor("precise"), C["thresholds_us"])) for e in part]
        one = r5.run_chunked(make, chunks, "t", "protocol", 1, self.directory / "one")
        two = r5.run_chunked(make, chunks, "t", "protocol", 2, self.directory / "two")
        strip = lambda rows: [{k: r[k] for k in ("key", "cost", "method_sha256")} for r in rows]
        self.assertEqual(strip(one), strip(two))
        (self.directory / "two" / "t-0001.json.gz").unlink()
        self.assertEqual(strip(r5.run_chunked(make, chunks, "t", "protocol", 2, self.directory / "two")), strip(one))


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix="study005-bundle-"))
        method = s5.cell_method("S", s5.anchor("precise"), C["thresholds_us"], name="x4/S")
        self.protocol = {"arms": {"x4/S": {"role": "x4", "method": method}}, "conditions": {},
                         "heldout": {"namespace": "test-study005-bundle", "episodes": [0, 3]},
                         "inputs": {"run_sha256": s5.run_digest(), "files": {}}}
        self.sha = "p" * 64
        tasks = lambda part: [s5.task(["x4/S", e], SMALL, "test-study005-bundle", C["name"], e, method,
                                      keep=["cost", "group_costs", "metrics", "counts", "ledger"]) for e in part]
        results = r5.run_chunked(tasks, [[0, 1, 2]], "b", self.sha, 1, self.directory / "chunks")
        self.scope = {"namespace": "test-study005-bundle", "episodes": [0, 3]}
        r5.write_records(results, self.protocol, self.sha, "heldout", self.directory, self.scope)
        self.planned = a5.heldout_plan(self.protocol)

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def load(self, directory=None):
        return a5.load_bundle(directory or self.directory, "heldout", self.protocol, self.sha, self.planned, self.scope)

    def test_the_bundle_loads(self):
        self.assertEqual(sorted(self.load()["x4/S"]), [0, 1, 2])

    def tamper(self, change):
        path = self.directory / "heldout-x4.json.gz"
        document = lp.read_gz(path)
        change(document)
        content = lp.write_gz(path, document)
        manifest = json.loads((self.directory / "heldout-manifest.json").read_text(encoding="utf-8"))
        manifest["files"]["x4"]["file_sha256"] = sha256_file(path)
        manifest["files"]["x4"]["content_sha256"] = content
        write_json(self.directory / "heldout-manifest.json", manifest)
        with self.assertRaises(a5.IntegrityError):
            self.load()

    def test_duplicates_gaps_other_methods_and_non_finite_costs_are_refused(self):
        self.tamper(lambda d: d["arms"]["x4/S"].append(dict(d["arms"]["x4/S"][0])))

    def test_record_scope_is_checked_even_if_rehashed(self):
        self.tamper(lambda d: d.update(namespace="another stream"))

    def test_wrong_horizon_is_refused(self):
        self.tamper(lambda d: d.update(episodes=[1, 4]))

    def test_spurious_intervention_is_refused(self):
        self.tamper(lambda d: d["arms"]["x4/S"][0].update(opportunity={"group": 0, "tick": 1, "world": "on"}))

    def test_boolean_is_not_a_cost_or_episode(self):
        self.tamper(lambda d: d["arms"]["x4/S"][0].update(cost=True, episode=False))

    def test_a_gap_is_refused(self):
        self.tamper(lambda d: d["arms"]["x4/S"].pop())

    def test_another_method_is_refused(self):
        self.tamper(lambda d: d["arms"]["x4/S"][0].update(method_sha256=digest({"other": 1})))

    def test_a_non_finite_cost_is_refused(self):
        self.tamper(lambda d: d["arms"]["x4/S"][1].update(cost=float("nan")))

    def test_a_copied_manifest_without_its_records_is_refused(self):
        copy = self.directory / "copy"
        copy.mkdir()
        shutil.copy(self.directory / "heldout-manifest.json", copy / "heldout-manifest.json")
        with self.assertRaises(a5.IntegrityError):
            self.load(copy)

    def test_another_scope_is_refused(self):
        with self.assertRaises(a5.IntegrityError):
            a5.load_bundle(self.directory, "heldout", self.protocol, self.sha, self.planned,
                           {"namespace": "test-study005-other", "episodes": [0, 3]})


class StatisticTests(unittest.TestCase):
    def test_g_takes_expectations_before_the_minimum(self):
        first = [1.0, -1.0] * 50
        second = [-1.0, 1.0] * 50
        g = a5.g_bounds(first, second, 0.05, seed=1, resamples=200)
        self.assertAlmostEqual(g["estimate"], 0.0, places=12)          # min of the means, not the mean of minima (-1)
        self.assertLessEqual(g["low"], 0.0)
        self.assertGreaterEqual(g["high"], 0.0)

    def test_overlap_covariance_prevents_counting_the_same_noise_twice(self):
        values = [-1.0, 1.0, 0.0, 1.0]
        check = a5.paired_integral_check(values, values)
        self.assertAlmostEqual(check["se"], 0, places=7)
        self.assertEqual(check["overlap"], 4)
        check = a5.paired_integral_check([-1.0, 1.0, -1.0, 1.0], [1.0, -1.0])
        self.assertAlmostEqual(check["se"] ** 2, 1 / 3 + 1 + 1)
        with self.assertRaises(a5.IntegrityError):
            a5.paired_integral_check([1.0, 2.0], values)

    def test_world_intervention_keys_and_ledger_are_checked_separately_from_method(self):
        key = {"group": 1, "tick": 2, "world": "mask"}
        plan = {"opportunities": {0: key}}
        ledger = dict(window_us=[1, 11], data=4, feedback=1, request=1, grant=1, ack=1,
                      idle=2, sensing_data=2, cpu_busy=[2])
        row = dict(episode=0, opportunity=key, status="ok", cost=1, ledger=ledger, wall_s=0.1)
        a5.check_record(row, None, plan, "world/mask")
        for change in (dict(opportunity=None), dict(opportunity=dict(key, group=0)),
                       dict(opportunity=dict(key, world="on")), dict(ledger=dict(ledger, idle=3)),
                       dict(ledger=dict(ledger, sensing_data=5)), dict(cost=True)):
            with self.subTest(change=change), self.assertRaises(a5.IntegrityError):
                a5.check_record(dict(row, **change), None, plan, "world/mask")

    def test_leave_one_out_uses_whole_pairs(self):
        d = a5.paired_diagnostics([2, 0, -1, 3], [-3, 4, 0, 1])
        self.assertEqual(d["wins_both"], 1)
        self.assertEqual(d["silent_difference_leave_one_out"], [1/3, 5/3])

    def test_readings(self):
        clear = [0.01 + 0.001 * (i % 3) for i in range(60)]
        self.assertEqual(a5.g_bounds(clear, clear, 0.05, seed=1, resamples=300)["reading"], "supported")
        negative = [-0.01 - 0.001 * (i % 3) for i in range(60)]
        self.assertEqual(a5.g_bounds(clear, negative, 0.05, seed=1, resamples=300)["reading"], "excluded")


class WorldTests(unittest.TestCase):
    def test_an_opportunity_world_matching_its_calendar_changes_nothing_later(self):
        """Overriding an opportunity to the state its own switch already has leaves the whole run as it was: the
        four worlds never lock later actions, they only set one switch."""
        config = replace(C["config"], ticks=90)
        scenario = make_scenario(config, "test-study005-worlds", C["name"], 0)
        method = method_from_dict(s5.cell_method("Q1/2", s5.anchor("precise"), C["thresholds_us"]))
        base = run_episode(config, scenario, method, PROFILE, record=True)
        u = lambda g, k: calendar_uniform(scenario.namespace, scenario.condition, scenario.episode, g, k)
        on = next((0, k) for k in range(60, 80) if u(0, k) < 0.5)
        off = next((0, k) for k in range(60, 80) if u(0, k) >= 0.5)
        for (group, tick), world in ((on, "on"), (off, "off")):
            again = run_episode(config, scenario, method, PROFILE, record=True,
                                opportunity={"group": group, "tick": tick, "world": world})
            self.assertEqual((again.cost, again.ledger, again.counts), (base.cost, base.ledger, base.counts))
            self.assertEqual([d["action"] for d in again.decisions], [d["action"] for d in base.decisions])

    def test_the_sample_plan_draws_from_its_own_keys(self):
        plan = r5.sample_plan({"name": C["name"], "config": SMALL}, "test-study005-plan", 5)
        again = r5.sample_plan({"name": C["name"], "config": SMALL}, "test-study005-plan", 5)
        self.assertEqual(plan, again)
        self.assertTrue(all(0 < s["p"] < 1 and s["n"] == len(r5.opportunities(SMALL)) for s in plan))
        self.assertEqual(len(r5.opportunities(SMALL)), SMALL["groups"] * SMALL["ticks"])


if __name__ == "__main__":
    unittest.main()
