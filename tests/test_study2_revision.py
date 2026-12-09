"""STUDY-002 revision: rules under the routing contract read what the analysis ranks, empty tables are the baseline,
and the corrected redraw is compared with the frozen one decision by decision."""

import copy
import json
import unittest
from pathlib import Path

from autonomy_lab import conditional as c
from autonomy_lab import conditional_stats as cs
from autonomy_lab import fleet as f
from autonomy_lab import study2
from autonomy_lab import study2_revision as r
from autonomy_lab.calibration import ServiceProfile
from autonomy_lab.study import method_from_dict

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ServiceProfile(json.loads((ROOT / "studies" / "study_001" / "calibration" / "profile.json").read_text(
    encoding="utf-8")))
SLOW = f.FleetConfig(groups=3, ticks=60, warmup_ticks=10, cpu_scale=8.0)
SILENT = f.Method("silent", False, "silent", f.Policy("history", threshold=0))
FAMILY = {family["name"]: family for family in r.FAMILIES}


class LegalFamilyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = f.make_scenario(SLOW, "test", "revision", 0)
        cls.base = f.run_episode(SLOW, cls.scenario, SILENT, PROFILE, record=True)
        cls.eligible = [d for d in cls.base.decisions if not d["skipped"] and not d["dark"]]

    def common_keys(self, family, n=2):
        counts = {}
        for d in self.eligible:
            key = r.family_key(d, family)
            counts[key] = counts.get(key, 0) + 1
        return sorted(counts, key=lambda k: (-counts[k], k))[:n]

    def test_a_deployed_rule_acts_exactly_at_the_keys_rebuilt_from_its_recorded_views(self):
        for name in ("history_silent", "history_quantized"):
            family = FAMILY[name]
            keys = self.common_keys(family) if name == "history_silent" else [
                key + "|symbol:0" for key in self.common_keys(FAMILY["history_silent"])]
            method = method_from_dict(r.family_method(family, keys, len(keys)))
            run = f.run_episode(SLOW, self.scenario, method, PROFILE, record=True)
            decided = [d for d in run.decisions if not d["skipped"]]
            self.assertGreater(sum(d["action"] == "fast" for d in decided), 0)
            for d in decided:
                with self.subTest(family=name, group=d["group"], tick=d["tick"]):
                    # The view rebuilt from the record, feedback symbol included, gives the deployed key.
                    expected = "fast" if not d["dark"] and method.policy.table_key(c.local_view(d)) in keys else "precise"
                    self.assertEqual(d["action"], expected)
            if name == "history_silent":
                self.assertEqual({r.family_key(d, family) for d in decided if d["action"] == "fast"}, set(keys))

    def test_empty_tables_make_the_baseline_and_methods_round_trip(self):
        for family in r.FAMILIES:
            described = r.family_method(family, [], 0)
            self.assertEqual(method_from_dict(described).describe(), described)
            self.assertFalse(method_from_dict(described).policy.reads_light)
            self.assertEqual(study2.rule_signature(described), ("always precise", family["feedback"] != "silent"))
        for name in ("history_silent", "history_free_q"):
            run = f.run_episode(SLOW, self.scenario, method_from_dict(r.family_method(FAMILY[name], [], 0)), PROFILE)
            self.assertEqual(run.cost, self.base.cost)
        # The paid and the empty broadcast read the same history features and pay the same airtime.
        paid, empty = (method_from_dict(r.family_method(FAMILY[n], [], 0))
                       for n in ("history_quantized", "history_uninformative"))
        self.assertEqual(paid.policy.history_cuts, empty.policy.history_cuts)
        runs = [f.run_episode(SLOW, self.scenario, m, PROFILE) for m in (paid, empty)]
        self.assertEqual(runs[0].ledger, runs[1].ledger)
        self.assertEqual(runs[0].cost, runs[1].cost)

    def test_the_offline_symbol_and_queue_keys_extend_the_history_key(self):
        d = self.eligible[0]
        base = r.family_key(d, FAMILY["history_silent"])
        self.assertEqual(r.family_key(d, FAMILY["history_quantized"]),
                         f"{base}|symbol:{int(d['backlog']['registered_us'] >= 1000)}")
        self.assertEqual(r.family_key(d, FAMILY["history_free_q"]),
                         f"{base}|{c.backlog_class(d['backlog']['total_us'], 1000)}")
        self.assertNotIn(d["bin"].split("-")[0], base.split("|"))


class StageTests(unittest.TestCase):
    def protocol(self):
        tuning = {"wall_s": 1.0, "workers": 1, "runs": 1, "conditions": {}}
        original = study2.read_json(ROOT / study2.PROTOCOL_PATH)
        for condition in original["conditions"]:
            tuning["conditions"][condition] = {"families": {family["name"]: {"selected": 0, "candidates": [
                {"k": 0, "fast_keys": [], "method": r.family_method(family, [], 0), "mean_J": 1.0}]}
                for family in r.FAMILIES}}
        return r.build_protocol(tuning, "t", original, "o", workers=4, memory_limit_mb=1024)

    def test_each_stage_sees_its_own_namespace_and_the_frozen_design(self):
        protocol = self.protocol()
        redraw, policies = r.stage_view(protocol, "full-history"), r.stage_view(protocol, "policies")
        original = study2.read_json(ROOT / study2.PROTOCOL_PATH)
        self.assertEqual((redraw["heldout"]["namespace"], redraw["heldout"]["full_history"]["episodes"]),
                         (original["heldout"]["namespace"], original["heldout"]["full_history"]["episodes"]))
        self.assertEqual(redraw["design"], original["design"])
        self.assertEqual(policies["heldout"]["namespace"], r.NAMESPACE)
        self.assertNotIn("design_a", policies["heldout"])
        self.assertEqual(list(policies["policies"]["slow_cpu"]), [family["name"] for family in r.FAMILIES])
        self.assertEqual(policies["rule_order"]["slow_cpu"], [family["name"] for family in r.FAMILIES])

    def test_the_corrected_redraw_must_choose_the_frozen_decisions(self):
        frozen = study2.read_json(ROOT / study2.HELDOUT_DIR / "poisson_full_history.json")
        protocol = study2.read_json(ROOT / study2.PROTOCOL_PATH)
        before = study2.analyze_full_history(protocol, "poisson", frozen)
        same = r.compare_redraws(frozen, copy.deepcopy(frozen), before, before)
        self.assertEqual(same["status_transitions"], {"possible -> possible": 104, "excluded -> excluded": 16})
        moved = copy.deepcopy(frozen)
        moved["records"][3]["tick"] += 1
        with self.assertRaisesRegex(cs.IntegrityError, "chose other decisions"):
            r.compare_redraws(frozen, moved, before, before)


if __name__ == "__main__":
    unittest.main()
