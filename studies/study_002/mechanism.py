"""Mechanism check for STUDY-002: does an artificially long hidden queue change the expected ranking?

For the sixteen pilot decisions of the full-history construction (calibration episodes 1000-1015, slow_cpu),
this inserts m background transactions of the largest background payload 500 us before the decision and
reruns the redraws of the unseen world with the same keys for every m, so each redraw is paired across m.
Only redraws that leave the leader's whole view and history unchanged count. Requests inserted this way are
not a natural process: the result shows whether the mechanism exists and how strong it is, never how often
it occurs. Nothing here enters the frozen design.

Run from the repository root:  python -B studies/study_002/mechanism.py --workers 8
"""

import argparse
import json
import math
import multiprocessing
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from autonomy_lab import conditional as c  # noqa: E402
from autonomy_lab import fleet as f  # noqa: E402
from autonomy_lab import study2  # noqa: E402
from autonomy_lab.calibration import ServiceProfile  # noqa: E402
from autonomy_lab.enumeration import Action  # noqa: E402
from autonomy_lab.study import PROFILE_PATH, config_for, digest, method_from_dict, read_json, source_digest, write_json  # noqa: E402

BURSTS = (0, 2, 4, 8)
LEAD_US = 500
_PROFILE = None


def _init(path: str) -> None:
    global _PROFILE
    _PROFILE = ServiceProfile(json.loads(Path(path).read_text(encoding="utf-8")))


def _run(task: dict) -> dict:
    config = config_for(task["condition"])
    scenario = f.make_scenario(config, task["namespace"], task["condition"], task["episode"])
    scenario = f.redraw_unseen(config, scenario, task["group"], task["after_us"], task["tick"], task["key"])
    if task["burst"]:
        at = task["sample_us"] - LEAD_US
        extra = tuple((at, config.traffic.payload_max, f"bg{i % config.traffic.stations}") for i in range(task["burst"]))
        background = scenario.background
        scenario = replace(scenario, background=tuple(b for b in background if b[0] <= at) + extra
                           + tuple(b for b in background if b[0] > at))
    forced = {(task["group"], task["tick"]): Action.FAST} if task["fast"] else {}
    result = f.run_episode(config, scenario, method_from_dict(study2.silent_method()), _PROFILE, record=True,
                           forced=forced, stop_tick=task["tick"] + task["window"] + 1)
    seen = next(d for d in result.decisions if (d["group"], d["tick"]) == (task["group"], task["tick"]))
    return {"key": task["id"], "identity": None if seen["skipped"] else digest(study2.identity(seen)),
            "backlog": seen.get("backlog"), "action": seen["action"],
            "cost": c.window_cost(result.stage_costs, config.warmup_ticks, task["tick"], task["window"])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--out", default=str(ROOT / "studies" / "study_002" / "calibration" / "mechanism.json"))
    args = parser.parse_args()
    pilot = read_json(ROOT / "studies" / "study_002" / "calibration" / "full_history_pilot.json")
    window = pilot["window"]
    started, source = time.perf_counter(), source_digest()
    config = config_for(pilot["condition"])
    tasks = []
    for record in pilot["records"]:
        for burst in BURSTS:
            for r in range(args.draws):
                for fast in (False, True):
                    tasks.append({"id": (record["episode"], burst, r, fast), "condition": pilot["condition"],
                                  "namespace": pilot["namespace"], "episode": record["episode"],
                                  "group": record["group"], "tick": record["tick"],
                                  "sample_us": config.sample_us(record["group"], record["tick"]),
                                  "after_us": record["history"]["registered_us"], "key": f"mechanism/{r}",
                                  "burst": burst, "fast": fast, "window": window})
    context = multiprocessing.get_context("spawn")
    with context.Pool(args.workers, initializer=_init, initargs=(str(ROOT / PROFILE_PATH),)) as pool:
        runs = {r["key"]: r for r in pool.map(_run, tasks, chunksize=1)}
    decisions = []
    for record in pilot["records"]:
        e, rows = record["episode"], {}
        for burst in BURSTS:
            pairs = []
            for r in range(args.draws):
                precise, fast = runs[(e, burst, r, False)], runs[(e, burst, r, True)]
                if precise["identity"] == record["identity"] and fast["identity"] == record["identity"]:
                    pairs.append({"draw": r, "D": fast["cost"] - precise["cost"],
                                  "backlog_us": precise["backlog"]["total_us"]})
            values = [p["D"] for p in pairs]
            mean = sum(values) / len(values) if values else None
            se = (math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1) / len(values))
                  if len(values) > 1 else None)
            rows[str(burst)] = {"accepted": len(pairs), "mean_D": mean, "se": se,
                                "mean_backlog_us": sum(p["backlog_us"] for p in pairs) / len(pairs) if pairs else None,
                                "pairs": pairs}
        # Paired change against no insertion, over redraws accepted at both levels.
        for burst in BURSTS[1:]:
            base = {p["draw"]: p["D"] for p in rows["0"]["pairs"]}
            change = [p["D"] - base[p["draw"]] for p in rows[str(burst)]["pairs"] if p["draw"] in base]
            rows[str(burst)]["paired_change"] = sum(change) / len(change) if change else None
        decisions.append({"episode": e, "group": record["group"], "tick": record["tick"], "bin": record["bin"],
                          "stratum": record["stratum"], "by_burst": rows})
    summary = {}
    for burst in BURSTS:
        means = [d["by_burst"][str(burst)]["mean_D"] for d in decisions if d["by_burst"][str(burst)]["mean_D"] is not None]
        summary[str(burst)] = {"decisions": len(means), "negative_means": sum(m < 0 for m in means),
                               "mean_of_means": sum(means) / len(means) if means else None,
                               "mean_backlog_us": (sum(d["by_burst"][str(burst)]["mean_backlog_us"] for d in decisions
                                                       if d["by_burst"][str(burst)]["mean_backlog_us"] is not None)
                                                   / max(1, len(means)))}
    sign_changes = sum(1 for d in decisions
                       if d["by_burst"]["0"]["mean_D"] is not None and d["by_burst"]["8"]["mean_D"] is not None
                       and (d["by_burst"]["0"]["mean_D"] > 0) != (d["by_burst"]["8"]["mean_D"] > 0))
    write_json(Path(args.out), {"purpose": "mechanism check only, not an incidence rate", "bursts": list(BURSTS),
                                "lead_us": LEAD_US, "payload_bytes": config.traffic.payload_max,
                                "draws": args.draws, "window": window, "source_sha256": source,
                                "pilot_sha256": digest(pilot), "wall_s": time.perf_counter() - started,
                                "summary": summary, "sign_changes_0_to_8": sign_changes, "decisions": decisions})
    for burst, entry in summary.items():
        print(f"burst {burst}: {entry}")
    print(f"decisions whose mean D changes sign between 0 and 8 inserted transactions: {sign_changes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
