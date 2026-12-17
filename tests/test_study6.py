"""STUDY-006: the crowding conditions, the cells, the free symbol and the antecedent probes (decision 0010)."""

from __future__ import annotations

import unittest
from dataclasses import replace

from autonomy_lab import study3 as s3
from autonomy_lab import study4 as s4
from autonomy_lab import study6 as s6
from autonomy_lab.fleet import make_scenario, run_episode
from autonomy_lab.study import config_to_dict, method_from_dict, read_json

PROFILE = s3.load_profile(s3.PROFILE_PATH)


class ConditionTests(unittest.TestCase):
    def test_thresholds_follow_study_003s_rule_at_the_scale(self):
        c = s6.condition("x32")
        self.assertEqual(c["name"], "poisson0.65-cpu32")
        self.assertEqual(c["config"].cpu_scale, 32)
        self.assertEqual(c["config"].traffic.load, 0.65)
        lead = c["config"].feedback_lead_us
        medians = {p: PROFILE.median_service_us(p) for p in ("fast", "refine", "precise")}
        self.assertEqual(c["thresholds_us"], [lead + 32 * medians["refine"],
                                              lead + 32 * (medians["precise"] - medians["fast"])])
        self.assertEqual(c["thresholds_us"], [5928, 23944])

    def test_the_precise_path_alone_outlasts_a_control_period_at_the_main_scale(self):
        # Decision 0010: the original ratio measures a race the processor has already decided.
        c = s6.condition("x32")
        self.assertGreater(c["median_service_us"]["precise"], c["config"].period_us)
        self.assertLess(c["median_service_us"]["coarse"] + c["median_service_us"]["refine"], c["config"].period_us)

    def test_the_committed_antecedent_plan_is_this_codes_plan(self):
        s6.check_antecedent_plan(read_json(s6.ANTECEDENT_PLAN_PATH))


class CellTests(unittest.TestCase):
    def test_cells_parse_and_reject_unknown_budgets(self):
        self.assertEqual(s6.cell_parts("S"), ("S", "0"))
        self.assertEqual(s6.cell_parts("F"), ("F", "1"))
        self.assertEqual(s6.cell_parts("Q1/8"), ("Q", "1/8"))
        self.assertEqual(s6.cell_parts("N1"), ("N", "1"))
        for bad in ("Q3/4", "Q", "S1", "F1/2", "X1"):
            with self.assertRaises(ValueError):
                s6.cell_parts(bad)

    def test_each_cell_gets_its_feedback_and_calendar(self):
        policy = s6.anchor("progressive")
        thresholds = s6.condition("x32")["thresholds_us"]
        silent = s6.cell_method("S", policy, thresholds)
        self.assertEqual((silent["feedback"], silent["thresholds_us"], "calendar" in silent), ("silent", [], False))
        q = s6.cell_method("Q1/8", policy, thresholds)
        self.assertEqual((q["feedback"], q["calendar"], q["thresholds_us"]), ("quantized", ["bernoulli", 0.125],
                                                                            thresholds))
        n = s6.cell_method("N1/2", policy, thresholds)
        self.assertEqual((n["feedback"], n["calendar"]), ("uninformative", ["bernoulli", 0.5]))
        free = s6.cell_method("F", policy, thresholds)
        self.assertEqual((free["feedback"], free["thresholds_us"], "calendar" in free), ("free", thresholds, False))
        masked = s6.cell_method("Q1/4", policy, thresholds, feedback="masked", name="R")
        self.assertEqual((masked["feedback"], masked["calendar"], masked["name"]), ("masked", ["bernoulli", 0.25], "R"))

    def test_quotas_give_the_silent_side_the_paid_sides_total(self):
        self.assertEqual(s6.quota("S"), len(s6.BUDGETS) * s6.quota("Q1/8"))
        self.assertEqual(s6.quota("F"), s6.quota("N1/2"))


class FreeSymbolTests(unittest.TestCase):
    def test_the_free_symbol_arrives_every_tick_at_no_airtime(self):
        c = s6.condition("x32")
        config = replace(c["config"], ticks=80)
        thresholds = c["thresholds_us"]
        scenario = make_scenario(config, "test-study006-free", c["name"], 0)
        free = run_episode(config, scenario, method_from_dict(s6.cell_method("F", s6.anchor("progressive"),
                                                                              thresholds)),
                           PROFILE, record=True)
        paid = run_episode(config, scenario, method_from_dict(s6.cell_method("Q1", s6.anchor("progressive"),
                                                                              thresholds)),
                           PROFILE, record=True)
        self.assertEqual(free.ledger["feedback"], 0)
        self.assertGreater(paid.ledger["feedback"], 0)
        late = [d for d in free.decisions if d["tick"] > 2 and not d["skipped"]]
        self.assertTrue(late)
        for d in late:
            symbol, started, delivered = d["view"]["feedback"]
            self.assertEqual(started, delivered)                     # composed and delivered at once
            self.assertEqual(d["sample_us"] - delivered, config.feedback_lead_us)


class ProbeTests(unittest.TestCase):
    def test_the_probes_return_their_records_and_never_the_cost(self):
        c = s6.condition("x32")
        config = config_to_dict(replace(c["config"], ticks=90))
        plan = read_json(s6.ANTECEDENT_PLAN_PATH)
        tasks = [t for t in s6.antecedent_tasks(plan) if t["condition"] == c["name"]]
        progressive = next(t for t in tasks if t["key"][0] == "progressive")
        predict = next(t for t in tasks if t["key"][0] == "predict")
        self.assertEqual(method_from_dict(predict["method"]).feedback, "quantized")
        self.assertEqual(method_from_dict(predict["method"]).policy.low.value, "progressive")
        s6._init({"ladder": str(s6.PROFILE_PATH)})
        for t in (progressive, predict):
            out = s6._run({**t, "config": config, "namespace": "test-study006-probe"})
            self.assertEqual(out["status"], "ok", out.get("error"))
            self.assertNotIn("cost", out)
        self.assertIn("crowding", out_probe := s6._run({**progressive, "config": config,
                                                         "namespace": "test-study006-probe"})["probe"])
        self.assertGreaterEqual(out_probe["crowding"]["charged"], out_probe["crowding"]["crowded"])

    def test_an_ordinary_task_runs_as_in_study_005(self):
        c = s6.condition("x32")
        config = config_to_dict(replace(c["config"], ticks=70))
        method = s6.cell_method("S", s6.anchor("fast"), c["thresholds_us"])
        s6._init({"ladder": str(s6.PROFILE_PATH)})
        out = s6._run(s6.task(["t"], config, "test-study006-run", c["name"], 0, method))
        self.assertEqual(out["status"], "ok", out.get("error"))
        self.assertIn("cost", out)


class DigestTests(unittest.TestCase):
    def test_analysis_modules_do_not_change_the_run_digest(self):
        self.assertIn("study6_analysis.py", s6.ANALYSIS_ONLY)
        self.assertIn("study6_cli.py", s6.ANALYSIS_ONLY)
        self.assertNotIn("study6.py", s6.ANALYSIS_ONLY)
        self.assertEqual(s6.run_digest(), s6.run_digest())


if __name__ == "__main__":
    unittest.main()
