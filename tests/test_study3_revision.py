"""STUDY-003's revision (decision 0006): shared history candidates, constructed capability examples, the
constant-symbol arm and the three-term decomposition."""

import unittest

from autonomy_lab import ladder_profile as lp
from autonomy_lab import study3 as s3
from autonomy_lab import study3_revision as r
from autonomy_lab.enumeration import Action

RANK = lp.read_gz(s3.RANK_PATH)
MAIN = s3.main_condition()


def families():
    return {cell: r.family(cell, RANK, MAIN["thresholds_us"]) for cell in r.TUNED}


class SharedFamilyTests(unittest.TestCase):
    def test_every_cell_of_an_action_set_shares_anchors_and_six_pure_history_tables(self):
        fams = families()
        for actions in s3.ACTION_SETS:
            cells = [f"{actions}-{info}" for info in s3.INFOS]
            shared = [[(e["actions"], e["base"]) for e in fams[c] if e["kind"] == "shared_history"] for c in cells]
            anchors = [[e["action"] for e in fams[c] if e["kind"] == "anchor"] for c in cells]
            with self.subTest(actions=actions):
                self.assertEqual(len(shared[0]), r.BUDGET["shared_history"])
                self.assertTrue(all(s == shared[0] for s in shared))
                self.assertTrue(all(a == s3.ACTION_SETS[actions] for a in anchors))
                for cell in cells:
                    for entry in fams[cell]:
                        if entry["kind"] == "shared_history":
                            # The quantized and free cells run them on their own broadcasts, ignoring the symbol.
                            self.assertEqual(entry["method"]["policy"]["split"], "")
                            self.assertTrue(r.ignores_symbol(entry["method"]))
        # The original null winners (k = 1) and the progressive silent winner (k = 2) are among the shared tables.
        for actions, wanted in (("exclusive", [("null", 1)]), ("progressive", [("null", 1), ("silent", 2)])):
            sources = [(e["source"], e["k"]) for e in fams[f"{actions}-quantized"] if e["kind"] == "shared_history"]
            for item in wanted:
                self.assertIn(item, sources)

    def test_equal_budgets_and_symbol_rules_only_where_a_symbol_arrives(self):
        fams = families()
        for cell, entries in fams.items():
            info = s3.cell_parts(cell)[1]
            with self.subTest(cell=cell):
                self.assertEqual(len(entries), r.BUDGET["candidates"])
                self.assertEqual([e["index"] for e in entries], list(range(len(entries))))
                own = [e for e in entries if e["kind"].startswith("own")]
                kind = "own_symbol" if info in ("quantized", "free") else "own_history"
                self.assertTrue(own and all(e["kind"] == kind for e in own))
                splits = {e["method"]["policy"]["split"] for e in own}
                self.assertEqual(splits, {"symbol"} if kind == "own_symbol" else {""})
                feedback = s3.INFOS[info]["feedback"]
                self.assertTrue(all(e["method"]["feedback"] == feedback for e in entries))

    def test_constructed_views_show_history_and_symbol_reactions_of_the_deployed_rule(self):
        for part in r.history_parts(3):
            self.assertEqual(r.table_rule("", "precise", ()).table_key(r.view_for(part, None)), part)
        cell = "progressive-quantized"
        entries = families()[cell]
        shared = next(e for e in entries if e["kind"] == "shared_history")
        symbol = next(e for e in entries if e["kind"] == "own_symbol")
        found = r.capability(cell, shared, 3)
        self.assertEqual((found["history"], found["symbol"]), (True, False))
        a, b = found["history_example"]["keys"]
        method = s3.method_from_dict(shared["method"])
        actions = [method.policy.decide(r.view_for(k, 0), True).value for k in (a, b)]
        self.assertEqual(actions, found["history_example"]["actions"])
        self.assertNotEqual(actions[0], actions[1])
        found = r.capability(cell, symbol, 3)
        self.assertTrue(found["symbol"])
        views = found["symbol_example"]["views"]
        self.assertEqual({k: v for k, v in views[0].items() if k != "feedback"},
                         {k: v for k, v in views[1].items() if k != "feedback"})
        self.assertNotEqual(views[0]["feedback"][0], views[1]["feedback"][0])
        self.assertNotEqual(*found["symbol_example"]["actions"])
        anchor = r.capability(cell, entries[2], 3)
        self.assertEqual((anchor["history"], anchor["symbol"], anchor["readiness"]), (False, False, True))


class ArmsAndContrastsTests(unittest.TestCase):
    def test_the_constant_arm_runs_the_quantized_winner_with_the_constant_symbol(self):
        fams = families()
        tuning = {"cells": {cell: {"candidates": entries, "selected": 16 if cell.endswith("quantized") else 0}
                            for cell, entries in fams.items()}}
        arms = r.arm_specs(tuning, MAIN)
        self.assertEqual(list(arms), r.ARMS)
        for actions in s3.ACTION_SETS:
            constant, paid = arms[r.CONSTANT[actions]]["method"], arms[f"{actions}-quantized"]["method"]
            self.assertEqual(constant["feedback"], "constant")
            self.assertEqual(constant["policy"], paid["policy"])
            self.assertEqual(constant["thresholds_us"], paid["thresholds_us"])
        self.assertEqual(arms["always_progressive"]["method"]["policy"]["low"], Action.PROGRESSIVE.value)
        self.assertFalse(r.ignores_symbol(arms["progressive-quantized"]["method"]))
        self.assertTrue(r.ignores_symbol(arms["progressive-silent"]["method"]))

    def test_the_three_terms_add_up_to_v_and_i_is_a_difference_of_contrasts(self):
        episodes = [0, 1, 2]
        costs = {arm: {e: 1.0 + 0.01 * i + 0.003 * e * (i % 3) for e in episodes} for i, arm in enumerate(r.ARMS)}
        values = r.contrast_series(r.PRIMARY + r.SECONDARY, costs, episodes)
        for actions, spec in r.DECOMPOSITIONS.items():
            for i in range(len(episodes)):
                total = sum(values[term][i] for term in spec["terms"])
                self.assertAlmostEqual(total, values[spec["total"]][i], places=12)
        self.assertEqual(values["I"], [a - b for a, b in zip(values["V_exclusive"], values["V_progressive"])])


if __name__ == "__main__":
    unittest.main()
