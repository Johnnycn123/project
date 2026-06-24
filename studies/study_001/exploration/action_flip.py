"""Exploratory, after the held-out results: one decision's action ranking under two hidden queues.

Codex's review of 4b8ad62 built this case. It uses the slow_cpu configuration, a diagnostic namespace
and scenario 2, and changes only group 1's decision at frame 70 (705000 us), fast or precise; every
other frame takes the precise path. A second scenario adds four 300-byte background requests that
become ready 300 us before that sample, so they wait in the queue, hidden from the leader. The leader's
local view at the decision is identical in all four runs, so any change in the ranking comes from the
hidden queue alone.

This is one chosen exogenous trajectory: it shows that the hidden queue can flip a single decision's
ranking, and says nothing about how often the expected ranking flips given a history (H1).

Run from the repository root: python -B studies/study_001/exploration/action_flip.py [output]
"""

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from autonomy_lab import calibration, study  # noqa: E402
from autonomy_lab.enumeration import Action  # noqa: E402
from autonomy_lab.fleet import Method, Policy, make_scenario, run_episode  # noqa: E402

CONFIG = study.config_for("slow_cpu")
AT = CONFIG.sample_us(1, 70)
OUT = ROOT / "studies" / "study_001" / "exploration" / "action_flip.json"
# J_fast - J_precise as the review reported it on 4b8ad62, before the corrections.
REVIEWED = {"original background": 0.00131028, "four hidden requests": -0.00079448}


class Once(Policy):
    """``low`` at group 1's frame 70 unless the image is dark; precise everywhere else."""

    def decide(self, view, progressive):
        return self.low if view.now_us == AT and not view.dark else Action.PRECISE


def main() -> int:
    out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else OUT
    profile = calibration.ServiceProfile(study.read_json(ROOT / study.PROFILE_PATH))
    original = make_scenario(CONFIG, "review-diagnostic", "rank", 2)
    extra = tuple((AT - 300, 300, f"bg{j}") for j in range(4))
    loaded = replace(original, background=tuple(sorted(original.background + extra)))
    runs = {}
    for name, scenario in (("original background", original), ("four hidden requests", loaded)):
        for action in (Action.FAST, Action.PRECISE):
            method = Method("single", False, "silent", Once("fixed", low=action))
            result = run_episode(CONFIG, scenario, method, profile, trace=True)
            row = next(r for r in result.trace["rows"] if r.get("frame") == 70 and r["group"] == 1)
            runs[f"{name}/{action.value}"] = {"J": result.cost, "action": row["action"], "bin": row["bin"],
                                              "view": row["view"], "delivered": row["delivered"]}
    views = {key: (run["view"], run["bin"]) for key, run in runs.items()}
    summary = {name: {"J_fast_minus_J_precise": runs[f"{name}/fast"]["J"] - runs[f"{name}/precise"]["J"],
                      "reviewed_on_4b8ad62": REVIEWED[name]} for name in REVIEWED}
    study.write_json(out, {"exploratory": True, "after_heldout": True, "condition": "slow_cpu",
                           "namespace": "review-diagnostic", "scenario": "rank/2", "group": 1, "frame": 70,
                           "decision_us": AT, "source_sha256": study.source_digest(),
                           "same_local_view_in_all_runs": len({repr(v) for v in views.values()}) == 1,
                           "summary": summary, "runs": runs})
    for name, entry in summary.items():
        print(f"{name:22s} J_fast - J_precise = {entry['J_fast_minus_J_precise']:+.8f} "
              f"(review on 4b8ad62: {entry['reviewed_on_4b8ad62']:+.8f})")
    print("same local view in all four runs:", len({repr(v) for v in views.values()}) == 1, "->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
