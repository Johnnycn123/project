"""STUDY-003 command line: how same-frame refinement changes the net value of paid queue feedback.

Stages, in order, and where their evidence goes (``studies/study_003``):

* ``sensing-measure`` times the ladder candidates, STUDY-001's legacy chain and the direct precise path on
  STUDY-001's frames under the committed plan ``sensing/plan.json`` (``sensing/measurement.json.gz``).
* ``sensing-select`` summarises the measurement and applies the plan's selection rule (``sensing/summary.json``,
  ``sensing/selection.json``) and writes the working point's replay profile (``sensing/profile.json``).
* ``opportunity`` runs the plan's candidate conditions with always progressive on the working point and keeps
  only sensing and opportunity statistics; the plan's rule picks the main condition (``opportunity.json``).

Wall-clock measurements are local software evidence; closed-loop results are virtual time. Every random stream
is derived from its namespace path with SHA-256, as in STUDY-001 and STUDY-002.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import subprocess
import sys
import time
from pathlib import Path

from . import calibration
from . import ladder_profile as lp
from .enumeration import Action
from .fleet import Method, Policy, make_scenario, run_episode
from .numeric import ordered_sum
from .study import (BASE, _peak_memory_mb, condition_config, config_from_dict, config_to_dict, method_from_dict,
                    read_json, sha256_file, write_json)

STUDY_DIR = Path("studies") / "study_003"
SENSING_DIR = STUDY_DIR / "sensing"
PLAN_PATH = SENSING_DIR / "plan.json"
MEASUREMENT_PATH = SENSING_DIR / "measurement.json.gz"
SUMMARY_PATH = SENSING_DIR / "summary.json"
SELECTION_PATH = SENSING_DIR / "selection.json"
PROFILE_PATH = SENSING_DIR / "profile.json"
OPPORTUNITY_PATH = STUDY_DIR / "opportunity.json"
ANCHOR_PROFILE_PATH = Path("studies") / "study_001" / "calibration" / "profile.json"


def git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], capture_output=True, text=True, check=True).stdout.strip()


def committed(*paths: Path) -> bool:
    """Whether every path is tracked and unchanged in the working tree."""
    names = [str(p) for p in paths]
    tracked = git("ls-files", "--", *names).splitlines()
    return len(tracked) == len(names) and not git("status", "--porcelain", "--", *names)


# --- sensing ---------------------------------------------------------------------------------------------


def command_sensing_measure(args: argparse.Namespace) -> int:
    plan = lp.check_plan(read_json(PLAN_PATH))
    if not args.allow_uncommitted and not committed(PLAN_PATH):
        raise SystemExit("commit the sensing plan before measuring: the selection rule must precede the data")
    anchor_path = Path(plan["anchor_profile"])
    if sha256_file(anchor_path) != plan["anchor_profile_sha256"]:
        raise SystemExit("the anchor profile differs from the one the plan names")
    anchor = read_json(anchor_path)
    started = time.perf_counter()
    document = lp.measure(plan, anchor, progress=lambda line: print(line, flush=True))
    document["plan_sha256"] = sha256_file(PLAN_PATH)
    document["plan_commit"] = None if args.allow_uncommitted else git("log", "-n", "1", "--format=%H", "--", str(PLAN_PATH))
    document["wall_s"] = time.perf_counter() - started
    out = Path(args.out)
    digest = lp.write_gz(out, document)
    checks = document["checks"]
    print(f"measured {len(document['records'])} frames x {plan['rounds']} rounds in {document['wall_s']:.0f} s; "
          f"anchor errors reproduced: {checks['anchor_errors_reproduced']}, errors repeat every round: "
          f"{checks['errors_repeat_every_round']} -> {out} (content sha256 {digest[:16]})")
    return 0 if checks["anchor_errors_reproduced"] and checks["errors_repeat_every_round"] else 1


def command_sensing_select(args: argparse.Namespace) -> int:
    measurement_path = Path(args.measurement)
    measurement = lp.read_gz(measurement_path)
    if measurement.get("kind") != lp.MEASUREMENT_KIND:
        raise SystemExit("expected a STUDY-003 sensing measurement")
    plan = read_json(PLAN_PATH)
    if measurement["plan"] != plan:
        raise SystemExit("the measurement ran another plan")
    if not (measurement["checks"]["anchor_errors_reproduced"] and measurement["checks"]["errors_repeat_every_round"]):
        raise SystemExit("the measurement failed its checks; it cannot select a working point")
    content = hashlib.sha256(lp.canonical(measurement)).hexdigest()
    summary = lp.summarize(measurement)
    summary.update(measurement_sha256=content, environment=measurement["environment"])
    selection = lp.select(summary, plan)
    selection.update(measurement_sha256=content, plan_sha256=sha256_file(PLAN_PATH))
    profile = lp.profile_document(measurement, content, selection["working_point"])
    write_json(Path(args.summary), summary)
    write_json(Path(args.selection), selection)
    write_json(Path(args.profile), profile, records_key="records")
    print(f"{selection['status']}: working point {selection['working_point']} of {len(selection['front'])} front, "
          f"{len(selection['feasible'])} feasible; profile {profile['version']} -> {args.profile}")
    return 0


# --- running episodes in parallel ------------------------------------------------------------------------

_PROFILES: dict = {}


def load_profile(path: Path):
    """A ladder profile (STUDY-003) or STUDY-001's service profile, by the document's kind."""
    document = read_json(path)
    if document.get("kind") == lp.PROFILE_KIND:
        return lp.LadderProfile(document)
    return calibration.ServiceProfile(document)


def _init(paths: dict) -> None:
    global _PROFILES
    _PROFILES = {name: load_profile(Path(path)) for name, path in paths.items()}


RESULT_FIELDS = ("cost", "group_costs", "metrics", "counts", "ledger", "diagnostics")


def _run(task: dict) -> dict:
    """One run. ``keep`` names the result fields returned; a stage that must not see closed-loop cost leaves
    ``cost`` and ``group_costs`` out. An exception or a non-finite cost is a failed run, kept as a record."""
    started = time.perf_counter()
    out = {"key": task["key"]}
    try:
        config = config_from_dict(task["config"])
        scenario = make_scenario(config, task["namespace"], task["condition"], task["episode"])
        forced = {(g, k): Action(a) for g, k, a in task.get("forced", ())}
        result = run_episode(config, scenario, method_from_dict(task["method"]), _PROFILES[task["profile"]],
                             diagnose=task.get("diagnose", False), forced=forced, stop_tick=task.get("stop_tick"),
                             record=task.get("record", False))
        if not math.isfinite(result.cost):
            raise ArithmeticError(f"non-finite cost {result.cost}")
        out["status"] = "ok"
        for name in task["keep"]:
            value = getattr(result, name) if name in RESULT_FIELDS else None
            out[name] = list(value) if name == "group_costs" else value
        if task.get("record"):
            out["decisions"] = list(result.decisions)
            out["stage_costs"] = [list(c) for c in result.stage_costs]
    except Exception as error:  # noqa: BLE001 - kept as a failed record
        out.update(status="failed", error=f"{type(error).__name__}: {error}")
    out["wall_s"] = time.perf_counter() - started
    out["peak_memory_mb"] = _peak_memory_mb()
    return out


def run_pool(tasks: list[dict], workers: int, profiles: dict, *, allow_failures: bool = False) -> list[dict]:
    """Run tasks in task order with ``profiles`` (name -> path) loaded once per worker. Stages before the frozen
    protocol stop at the first failed run; held-out stages keep failed runs for the frozen failure rule."""
    if workers <= 1:
        _init(profiles)
        results = [_run(task) for task in tasks]
    else:
        context = multiprocessing.get_context("spawn")
        with context.Pool(workers, initializer=_init, initargs=(profiles,)) as pool:
            results = pool.map(_run, tasks, chunksize=max(1, len(tasks) // (workers * 8)))
    failed = [r for r in results if r["status"] != "ok"]
    if failed and not allow_failures:
        raise RuntimeError(f"{len(failed)} runs failed, first {failed[0]['key']}: {failed[0]['error']}")
    return results


# --- opportunity statistics and the main condition ------------------------------------------------------


def condition_name(load: float, scale: float) -> str:
    return f"poisson{load:.2f}-cpu{scale:g}"


def condition_spec(load: float, scale: float) -> dict:
    return {"traffic": {"kind": "poisson", "load": load}, "cpu_scale": scale}


ALWAYS_PROGRESSIVE = Method("always_progressive", True, "silent", Policy("fixed", low=Action.PROGRESSIVE))


def _quantiles(values: list, points=(0.1, 0.5, 0.9)) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {f"p{int(p * 100)}": None for p in points}
    return {f"p{int(p * 100)}": ordered[min(int(p * len(ordered)), len(ordered) - 1)] for p in points}


def opportunity_statistics(runs: list[dict], profile, scale: float) -> dict:
    """Sensing and opportunity statistics of one condition's always-progressive runs; no closed-loop cost."""
    counts, cpu = {}, {}
    waits, refines = [], []
    for run in runs:
        diagnostics = run["diagnostics"]
        for key, value in diagnostics["counts"].items():
            counts[key] = counts.get(key, 0) + value
        for key, value in diagnostics["cpu"].items():
            cpu[key] = cpu.get(key, 0) + value
        waits += diagnostics["raw"]["waits_us"].get("progressive", [])
        refines += diagnostics["raw"]["refine_us"]
    refined = counts.get("progressive|refined_sent", 0)
    coarse = counts.get("progressive|coarse_sent_refine_later", 0) + counts.get("progressive|coarse_sent_no_refine", 0)
    frames = sum(v for k, v in counts.items() if k.startswith("frames|"))
    coarse_us = math.ceil(profile.median_service_us("fast") * scale)
    precise_us = math.ceil(profile.median_service_us("precise") * scale)
    wait_median = _quantiles(waits)["p50"]
    return {
        "episodes": len(runs), "frames": frames, "skipped_cpu": counts.get("frames|skipped", 0),
        "progressive_outcomes": {k.split("|", 1)[1]: v for k, v in counts.items() if k.startswith("progressive|")},
        "refined_on_air": refined, "coarse_on_air": coarse,
        "in_time_share": refined / (refined + coarse) if refined + coarse else None,
        "wait_us": {**_quantiles(waits), "mean": ordered_sum(waits) / len(waits) if waits else None, "n": len(waits)},
        "refine_service_us": {**_quantiles(refines), "n": len(refines)},
        "median_service_us": {"coarse": coarse_us, "precise": precise_us,
                              "refine": math.ceil(profile.median_service_us("refine") * scale)},
        "h2_ratio": wait_median / (precise_us - coarse_us) if waits and precise_us > coarse_us else None,
        "cpu_busy_us_per_episode": {k: v / len(runs) for k, v in sorted(cpu.items()) if k.startswith("busy_us")},
        "refine_off_air_us_per_episode": cpu.get("refine_off_air_us", 0) / len(runs),
        "first_job_delay_us_mean": (cpu.get("queue_delay_sum_us|progressive", 0) + cpu.get("queue_delay_sum_us|precise", 0))
        / max(1, frames - counts.get("frames|skipped", 0)),
    }


def choose_condition(stats: dict, rule: dict, low_increment: bool) -> dict:
    """The plan's main-condition rule: overlap, distance of q to 0.5, ties by processor scale then load."""
    low, high = rule["in_time_band"]

    def order(name):
        entry = stats[name]
        return (entry["cpu_scale"], abs(entry["load"] - 0.35), name)

    overlapping = [n for n, e in stats.items()
                   if low_increment and e["in_time_share"] is not None and low <= e["in_time_share"] <= high]
    if overlapping:
        distance = {n: abs(stats[n]["in_time_share"] - 0.5) for n in overlapping}
        best = min(distance.values())
        tied = sorted((n for n in overlapping if distance[n] <= best + rule["tie"]), key=order)
        return {"status": "covered", "overlapping": sorted(overlapping, key=order), "tied": tied, "main": tied[0],
                "h3_antecedent": "verified by the opportunity statistics"}
    def gap(name):
        q = stats[name]["in_time_share"]
        return math.inf if q is None else max(low - q, q - high, 0.0)
    distance = {n: gap(n) for n in stats}
    best = min(distance.values())
    tied = sorted((n for n in stats if distance[n] <= best + rule["tie"]), key=order)
    return {"status": "not covered", "overlapping": [], "tied": tied, "main": tied[0],
            "h3_antecedent": "unverified: no candidate condition overlaps; the closed loop also runs STUDY-001's anchor"}


def command_opportunity(args: argparse.Namespace) -> int:
    plan = lp.check_plan(read_json(PLAN_PATH))
    selection = read_json(SELECTION_PATH)
    if not args.allow_uncommitted and not committed(PLAN_PATH, SELECTION_PATH, PROFILE_PATH):
        raise SystemExit("commit the plan, the selection and the profile before the opportunity statistics")
    profile_doc = read_json(PROFILE_PATH)
    if profile_doc["ladder"]["name"] != selection["working_point"]:
        raise SystemExit("the profile is not the selected working point's")
    rule = plan["opportunity"]
    first, last = rule["episodes"]
    conditions = {condition_name(load, scale): (load, scale) for load in rule["loads"] for scale in rule["cpu_scales"]}
    method = ALWAYS_PROGRESSIVE.describe()
    tasks = [{"key": (name, e), "config": config_to_dict(condition_config(BASE, condition_spec(*spec))),
              "namespace": rule["namespace"], "condition": name, "episode": e, "method": method, "profile": "ladder",
              "diagnose": "raw", "keep": ["diagnostics", "counts", "ledger"]}
             for name, spec in conditions.items() for e in range(first, last)]
    started = time.perf_counter()
    runs = run_pool(tasks, args.workers, {"ladder": str(PROFILE_PATH)})
    profile = lp.LadderProfile(profile_doc)
    stats = {}
    for name, (load, scale) in conditions.items():
        mine = [r for r in runs if r["key"][0] == name]
        stats[name] = {"load": load, "cpu_scale": scale, **opportunity_statistics(mine, profile, scale)}
        band = rule["h2_ratio_band"]
        ratio = stats[name]["h2_ratio"]
        stats[name]["h2_same_order"] = ratio is not None and band[0] <= ratio <= band[1]
    low_increment = selection["candidates"][selection["working_point"]]["checks"].get("low_increment", False)
    outcome = choose_condition(stats, rule, low_increment)
    document = {"plan_sha256": sha256_file(PLAN_PATH), "selection_sha256": sha256_file(SELECTION_PATH),
                "profile_sha256": sha256_file(PROFILE_PATH), "profile_version": profile_doc["version"],
                "working_point": selection["working_point"], "low_increment": low_increment,
                "namespace": rule["namespace"], "episodes": [first, last], "method": method,
                "runs": len(runs), "wall_s": time.perf_counter() - started, "workers": args.workers,
                "peak_worker_memory_mb": max((r["peak_memory_mb"] or 0) for r in runs),
                "conditions": stats, "outcome": outcome,
                "note": "only sensing and opportunity statistics are kept; no closed-loop cost is stored or read"}
    write_json(Path(args.out), document)
    for name, entry in stats.items():
        print(f"{name:20s} q {entry['in_time_share']:.3f}  wait p50 {entry['wait_us']['p50']}  "
              f"h2 ratio {entry['h2_ratio']:.2f}  skipped {entry['skipped_cpu']}")
    print(f"{outcome['status']}: main condition {outcome['main']} (tied {outcome['tied']}) -> {args.out}")
    return 0


# --- entry -------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_study3", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("sensing-measure", help="time the ladder candidates on STUDY-001's frames")
    p.add_argument("--out", default=str(MEASUREMENT_PATH))
    p.add_argument("--allow-uncommitted", action="store_true", help="for tests only: skip the commit check")
    p.set_defaults(run=command_sensing_measure)
    p = commands.add_parser("sensing-select", help="apply the plan's selection rule and write the profile")
    p.add_argument("--measurement", default=str(MEASUREMENT_PATH))
    p.add_argument("--summary", default=str(SUMMARY_PATH))
    p.add_argument("--selection", default=str(SELECTION_PATH))
    p.add_argument("--profile", default=str(PROFILE_PATH))
    p.set_defaults(run=command_sensing_select)
    p = commands.add_parser("opportunity", help="opportunity statistics of the candidate conditions; main condition")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(OPPORTUNITY_PATH))
    p.add_argument("--allow-uncommitted", action="store_true", help="for tests only: skip the commit check")
    p.set_defaults(run=command_opportunity)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
