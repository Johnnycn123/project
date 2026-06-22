"""Exploratory, outside the frozen protocol: would a better-lit floor let the fast path win, and would
free knowledge of the true queue then be worth anything?

The protocol's tuning found the precise path best everywhere, so the queue never had a decision to
change. Most of the fast path's error comes from dim frames, so this check reruns the poisson
condition with brighter light mixes. Every mix uses the same calibration-namespace seeds under its own
condition label, so the disturbances and background traffic match across mixes and differ from tuning.

Run from the repository root: python -B studies/study_001/exploration/sensing_mix.py [workers] [output]
"""

import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from autonomy_lab import stats, study  # noqa: E402
from autonomy_lab.enumeration import Action  # noqa: E402
from autonomy_lab.fleet import Method, Policy  # noqa: E402

MIXES = {
    "protocol": {},
    "no dim or dark": {"light_mix": (("normal", 0.6), ("bright", 0.4))},
    "bright and clean": {"light_mix": (("bright", 1.0),), "noisy_share": 0.0},
}
EPISODES = 8
LABEL = "sensing-mix"
OUT = ROOT / "studies" / "study_001" / "exploration" / "sensing_mix.json"


def main() -> int:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    out = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else OUT
    fixed = [Method(f"always_{action.value}", True, "silent", Policy("fixed", low=action))
             for action in (Action.FAST, Action.PRECISE, Action.PROGRESSIVE)]
    families = {"exclusive": study.candidates("r0_oracle"), "progressive": study.candidates("r1_oracle")}
    methods = fixed + families["exclusive"] + families["progressive"]
    tasks = []
    for mix, changes in MIXES.items():
        config = replace(study.config_for("poisson"), **changes)
        for episode in range(EPISODES):
            for index, method in enumerate(methods):
                tasks.append(study.task(config, LABEL, "calibration", episode, method.describe(),
                                        extra={"mix": mix, "index": index}))
    source = study.source_digest()
    started = time.perf_counter()
    records = study.require_ok(study.run_tasks(tasks, workers, ROOT / study.PROFILE_PATH), "exploration")
    wall = time.perf_counter() - started
    summary = {}
    for mix in MIXES:
        cost = {}
        for record in records:
            if record["mix"] == mix:
                cost.setdefault(record["index"], {})[record["episode"]] = record["cost"]
        series = {index: [cost[index][e] for e in range(EPISODES)] for index in cost}
        always = {method.name: series[index] for index, method in enumerate(fixed)}
        entry = {"always": {name: sum(c) / EPISODES for name, c in always.items()},
                 "fast_minus_precise": stats.paired(always["always_fast"], always["always_precise"]).as_dict(),
                 "fast_wins_episodes": sum(f < p for f, p in zip(always["always_fast"], always["always_precise"]))}
        offset = len(fixed)
        for mode, options in families.items():
            allowed = ["always_fast", "always_precise"] + (["always_progressive"] if mode == "progressive" else [])
            best_fixed = min(allowed, key=lambda name: sum(always[name]))
            indices = range(offset, offset + len(options))
            best = min(indices, key=lambda i: (sum(series[i]), i))
            entry[mode] = {"best_fixed": best_fixed, "best_oracle_threshold_us": options[best - offset].policy.threshold,
                           "free_queue_value": stats.paired(always[best_fixed], series[best]).as_dict()}
            offset += len(options)
        summary[mix] = entry
    study.write_json(out, {"exploratory": True, "base_condition": "poisson", "namespace": "calibration",
                           "condition_label": LABEL, "episodes": EPISODES, "mixes": {k: {key: list(map(list, v))
                           if key == "light_mix" else v for key, v in changes.items()} for k, changes in MIXES.items()},
                           "source_sha256": source, "wall_s": wall, "summary": summary})
    for mix, entry in summary.items():
        print(f"{mix:18s}", {k: round(v, 3) for k, v in entry["always"].items()},
              f"fast-precise {entry['fast_minus_precise']['mean']:+.3f}, fast wins {entry['fast_wins_episodes']}/{EPISODES}",
              {mode: (entry[mode]["best_fixed"], entry[mode]["best_oracle_threshold_us"],
                      round(entry[mode]["free_queue_value"]["mean"], 4)) for mode in families})
    print(f"{len(records)} runs in {wall:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
