"""STUDY-003 command line: how same-frame refinement changes the net value of paid queue feedback.

Stages, in order, and where their evidence goes (``studies/study_003``):

* ``sensing-measure`` times the ladder candidates, STUDY-001's legacy chain and the direct precise path on
  STUDY-001's frames under the committed plan ``sensing/plan.json`` (``sensing/measurement.json.gz``).
* ``sensing-select`` summarises the measurement and applies the plan's selection rule (``sensing/summary.json``,
  ``sensing/selection.json``) and writes the working point's replay profile (``sensing/profile.json``).
* ``opportunity`` runs the plan's candidate conditions with always progressive on the working point and keeps
  only sensing and opportunity statistics; the plan's rule picks the main condition (``opportunity.json``).
* ``rank`` runs each cell's fixed anchors on the ranking episodes, records the best one and forces the other
  actions at sampled decisions to rank the legal history keys (``calibration/rank.json.gz``); ``tune`` evaluates
  every cell's equal-budget family on the tuning episodes (``calibration/tuning.json.gz``); ``pilot`` runs the
  selected rules and the references on fresh episodes to fix the held-out sample size
  (``calibration/pilot.json.gz``).
* ``dry-run`` rehearses the held-out stage and its analysis on spare episodes; ``freeze`` writes
  ``protocol.json``, which must be committed before ``heldout`` runs the frozen arms (``heldout/``).

The stages before the frozen protocol, and the held-out runs, are tied by the run digest: the package source
without the analysis-only modules (``study3_analysis``, ``svgplot``), which cannot change a run.

Wall-clock measurements are local software evidence; closed-loop results are virtual time. Every random stream
is derived from its namespace path with SHA-256, as in STUDY-001 and STUDY-002.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import uuid
from datetime import datetime, timezone
import math
import multiprocessing
import random
import subprocess
import sys
import time
from pathlib import Path

from . import calibration
from . import ladder_profile as lp
from . import stats
from .calibration import derive_seed
from .conditional import eligibility, local_view, window_cost
from .enumeration import Action
from .fleet import Method, Policy, make_scenario, run_episode
from .numeric import ordered_sum
from .study import (BASE, _peak_memory_mb, condition_config, config_from_dict, config_to_dict, digest,
                    method_from_dict, read_json, sha256_file, source_digest, write_json)

STUDY_DIR = Path("studies") / "study_003"
SENSING_DIR = STUDY_DIR / "sensing"
PLAN_PATH = SENSING_DIR / "plan.json"
MEASUREMENT_PATH = SENSING_DIR / "measurement.json.gz"
SUMMARY_PATH = SENSING_DIR / "summary.json"
SELECTION_PATH = SENSING_DIR / "selection.json"
PROFILE_PATH = SENSING_DIR / "profile.json"
OPPORTUNITY_PATH = STUDY_DIR / "opportunity.json"
ANCHOR_PROFILE_PATH = Path("studies") / "study_001" / "calibration" / "profile.json"
RANK_PATH = STUDY_DIR / "calibration" / "rank.json.gz"
TUNING_PATH = STUDY_DIR / "calibration" / "tuning.json.gz"
PILOT_PATH = STUDY_DIR / "calibration" / "pilot.json.gz"
PROTOCOL_PATH = STUDY_DIR / "protocol.json"
HELDOUT_DIR = STUDY_DIR / "heldout"
RUNS_DIR = Path("runs") / "study_003"
PROFILES = {"ladder": str(PROFILE_PATH), "anchor": str(ANCHOR_PROFILE_PATH)}


def git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], capture_output=True, text=True, check=True).stdout.strip()


def committed(*paths: Path) -> bool:
    """Whether every path is tracked and unchanged in the working tree."""
    names = [str(p) for p in paths]
    tracked = git("ls-files", "--", *names).splitlines()
    return len(tracked) == len(names) and not git("status", "--porcelain", "--", *names)


ANALYSIS_ONLY = ("study3_analysis.py", "svgplot.py")


def run_digest(directory: Path | None = None) -> str:
    """SHA-256 over the package's Python files that can change a run: every module but the analysis-only ones,
    by name and content with LF line ends, as ``study.source_digest`` computes it."""
    directory = Path(__file__).resolve().parent if directory is None else Path(directory)
    hasher = hashlib.sha256()
    for path in sorted(directory.glob("*.py")):
        if path.name in ANALYSIS_ONLY:
            continue
        hasher.update(path.name.encode("utf-8") + b"\0")
        hasher.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return hasher.hexdigest()


def run_unchanged(digest: str) -> None:
    if run_digest() != digest:
        raise ValueError("the code that runs episodes changed while the stage was executing; run it again")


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
            decisions = list(result.decisions)
            if task.get("sample"):
                # A ranking baseline returns a uniform draw of its eligible decisions, not the whole table.
                sample = task["sample"]
                eligible = [d for d in decisions if eligibility(d, config, sample["window"]) is None]
                draw = random.Random(derive_seed(*sample["seed"]))
                decisions = sorted(draw.sample(eligible, min(sample["count"], len(eligible))),
                                   key=lambda d: (d["tick"], d["group"]))
            if task.get("pick"):
                # A branch needs its forced decision back, not the whole table.
                decisions = [d for d in decisions if [d["group"], d["tick"]] == list(task["pick"])]
            out["decisions"] = decisions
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


# --- the closed-loop design ---------------------------------------------------------------------------------

DELTA_J = 0.05      # STUDY-001's frozen practical difference in J
WINDOW = 10         # STUDY-002's frozen branch window in control ticks
# STUDY-002's legal history key (revision protocol): group, smoothed grant delay against 700 us, whether the latest
# grant waited behind other frames, whether a transaction of the leader's own is outstanding, and whether its last
# acknowledgement is at least 3000 us old.
HISTORY_CUTS = [["smoothed_delay_us", [700.0]], ["last_delay_us", [300.0]], ["outstanding", [1.0]],
                ["since_ack_us", [3000.0]]]
ACTION_SETS = {"exclusive": ["precise", "fast"], "progressive": ["precise", "fast", "progressive"]}
INFOS = {
    "silent": {"feedback": "silent", "split": "", "diagnostic": False,
               "reads": "the legal history key; no broadcast"},
    "null": {"feedback": "uninformative", "split": "", "diagnostic": False,
             "reads": "the legal history key while the arbiter broadcasts a constant one-byte symbol at the quantized "
                      "broadcast's opportunities, charged on the channel: its airtime and timing without content"},
    "quantized": {"feedback": "quantized", "split": "symbol", "diagnostic": False,
                  "reads": "the legal history key and the latest broadcast symbol: the registered remaining airtime "
                           "against two thresholds when the broadcast starts, one byte charged on the channel"},
    "free": {"feedback": "free", "split": "symbol", "diagnostic": True,
             "reads": "the legal history key and the same symbol composed at each opportunity from the registered "
                      "queue at no airtime: a diagnostic of this family, not a bound"},
}
CELLS = [f"{r}-{i}" for r in ACTION_SETS for i in INFOS]
BUDGET = {"rank_episodes": 40, "rank_decisions": 24, "tune_episodes": 60, "candidates": 14, "pilot_episodes": 64,
          "dry_run_episodes": 6}
NAMESPACES = {"rank": "study003-rank", "tune": "study003-tune", "pilot": "study003-pilot",
              "dry_run": "study003-dryrun", "heldout": "study003-heldout"}
LEVEL = 1 - 0.05 / 3   # Bonferroni over the three primary comparisons
SAMPLE_SIZE = {"target_half_width": DELTA_J / 4, "level": LEVEL, "min": 200, "max": 2000}
REFERENCES = {
    "always_precise": {"cell": "exclusive-silent", "action": "precise", "profile": "ladder"},
    "always_progressive": {"cell": "progressive-silent", "action": "progressive", "profile": "ladder"},
    "anchor_precise": {"cell": "exclusive-silent", "action": "precise", "profile": "anchor"},
}


def cell_parts(cell: str) -> tuple[str, str]:
    actions, info = cell.split("-")
    if actions not in ACTION_SETS or info not in INFOS:
        raise ValueError(f"unknown cell {cell!r}")
    return actions, info


def main_condition(path: Path = OPPORTUNITY_PATH) -> dict:
    """The main condition the opportunity statistics chose, its configuration and the quantizer thresholds:
    the broadcast lead plus the refinement's median service, and the lead plus the direct precise path's median
    excess over the coarse stage, both at the condition's processor scale."""
    document = read_json(path)
    name = document["outcome"]["main"]
    entry = document["conditions"][name]
    spec = condition_spec(entry["load"], entry["cpu_scale"])
    medians, lead = entry["median_service_us"], BASE.feedback_lead_us
    return {"name": name, "spec": spec, "config": condition_config(BASE, spec),
            "thresholds_us": [lead + medians["refine"], lead + medians["precise"] - medians["coarse"]],
            "status": document["outcome"]["status"], "opportunity_sha256": sha256_file(path)}


def _cuts() -> tuple:
    return tuple((name, tuple(float(x) for x in cuts)) for name, cuts in HISTORY_CUTS)


def anchor_policy(action: str) -> Policy:
    return Policy("fixed", low=Action(action))


def table_policy(info: str, base: str, actions) -> Policy:
    return Policy("action_table", high=Action(base), split=INFOS[info]["split"], history_cuts=_cuts(),
                  actions=tuple((key, action) for key, action in actions))


def cell_method(cell: str, policy: Policy, thresholds) -> dict:
    actions, info = cell_parts(cell)
    feedback = INFOS[info]["feedback"]
    return Method(cell, actions == "progressive", feedback, policy,
                  tuple(thresholds) if INFOS[info]["split"] == "symbol" else ()).describe()


def decision_key(decision: dict, info: str) -> str:
    """The key a cell's table reads at a recorded decision: the legal history key, plus the delivered symbol."""
    return table_policy(info, "precise", ()).table_key(local_view(decision))


def _task(key, config: dict, namespace: str, condition: str, episode: int, method: dict, **options) -> dict:
    return {"key": key, "config": config, "namespace": namespace, "condition": condition, "episode": episode,
            "method": method, "profile": options.pop("profile", "ladder"), "keep": options.pop("keep", ["cost"]),
            **options}


def _mean(values) -> float:
    values = list(values)
    return ordered_sum(values) / len(values)


# --- ranking: forced branches on each cell's best fixed anchor ---------------------------------------------


def rank_cell(cell: str, base: str, rows: list[dict]) -> list[dict]:
    """Keys ordered from the most to the least favourable switch away from the base action: per key the
    alternative with the lowest mean D, ties in the action set's order, keys by that mean then name."""
    alternatives = [a for a in ACTION_SETS[cell_parts(cell)[0]] if a != base]
    by_pair: dict = {}
    for row in rows:
        by_pair.setdefault((row["key"], row["alternative"]), []).append(row["D"])
    keys = sorted({key for key, _ in by_pair})
    ranked = []
    for key in keys:
        options = [(_mean(by_pair[(key, a)]), alternatives.index(a), a, len(by_pair[(key, a)]))
                   for a in alternatives if (key, a) in by_pair]
        mean_d, _, alternative, n = min(options)
        ranked.append({"key": key, "alternative": alternative, "mean_D": mean_d, "n": n,
                       "by_alternative": {a: {"mean_D": _mean(by_pair[(key, a)]), "n": len(by_pair[(key, a)])}
                                          for a in alternatives if (key, a) in by_pair}})
    return sorted(ranked, key=lambda item: (item["mean_D"], item["key"]))


def command_rank(args: argparse.Namespace) -> int:
    source, started = run_digest(), time.perf_counter()
    main = main_condition()
    config, namespace = main["config"], NAMESPACES["rank"]
    config_dict = config_to_dict(config)
    episodes = list(range(BUDGET["rank_episodes"]))
    profiles = {"ladder": str(PROFILE_PATH)}
    tasks = [_task(["anchor", cell, action, e], config_dict, namespace, main["name"], e,
                   cell_method(cell, anchor_policy(action), main["thresholds_us"]))
             for cell in CELLS for action in ACTION_SETS[cell_parts(cell)[0]] for e in episodes]
    anchors = run_pool(tasks, args.workers, profiles)
    document = {"condition": main, "namespace": namespace, "episodes": episodes, "window": WINDOW,
                "history_cuts": HISTORY_CUTS, "budget": BUDGET, "source_sha256": source, "cells": {}}
    document["condition"] = {k: v for k, v in main.items() if k != "config"}
    runs = len(tasks)
    for cell in CELLS:
        action_set = ACTION_SETS[cell_parts(cell)[0]]
        costs = {a: [r["cost"] for r in anchors if r["key"][1] == cell and r["key"][2] == a] for a in action_set}
        means = {a: _mean(costs[a]) for a in action_set}
        base = min(action_set, key=lambda a: (means[a], action_set.index(a)))
        base_method = cell_method(cell, anchor_policy(base), main["thresholds_us"])
        tasks = [_task(["base", cell, e], config_dict, namespace, main["name"], e, base_method, record=True,
                       sample={"seed": [namespace, "rank", cell, e], "count": BUDGET["rank_decisions"],
                               "window": WINDOW}) for e in episodes]
        bases = {r["key"][2]: r for r in run_pool(tasks, args.workers, profiles)}
        branch_tasks = []
        for e, run in bases.items():
            for d in run["decisions"]:
                for alternative in (a for a in action_set if a != base):
                    branch_tasks.append(_task(["branch", cell, e, d["group"], d["tick"], alternative], config_dict,
                                              namespace, main["name"], e, base_method, record=True,
                                              forced=[[d["group"], d["tick"], alternative]],
                                              stop_tick=d["tick"] + WINDOW + 1, pick=[d["group"], d["tick"]]))
        branches = run_pool(branch_tasks, args.workers, profiles)
        runs += len(tasks) + len(branch_tasks)
        info = cell_parts(cell)[1]
        rows, mismatches = [], 0
        for branch in branches:
            _, _, e, group, tick, alternative = branch["key"]
            original = next(d for d in bases[e]["decisions"] if (d["group"], d["tick"]) == (group, tick))
            forced = branch["decisions"][0]
            same_prefix = (forced["view"] == original["view"] and forced["history"] == original["history"]
                           and forced["action"] == alternative and forced["forced"])
            mismatches += not same_prefix
            rows.append({"episode": e, "group": group, "tick": tick, "key": decision_key(original, info),
                         "alternative": alternative, "same_prefix": same_prefix,
                         "D": window_cost(branch["stage_costs"], config.warmup_ticks, tick, WINDOW)
                         - window_cost(bases[e]["stage_costs"], config.warmup_ticks, tick, WINDOW)})
        if mismatches:
            raise RuntimeError(f"{cell}: {mismatches} branches did not share their baseline's prefix")
        document["cells"][cell] = {"anchor_costs": costs, "anchor_means": means, "base": base,
                                   "base_costs": [bases[e]["cost"] for e in episodes], "rows": rows,
                                   "ranking": rank_cell(cell, base, rows)}
        print(f"{cell:24s} base {base:11s} anchors {({a: round(m, 4) for a, m in means.items()})} "
              f"{len(rows)} branches, top {[(x['key'], x['alternative'], round(x['mean_D'], 4)) for x in document['cells'][cell]['ranking'][:3]]}",
              flush=True)
    run_unchanged(source)
    document.update(runs=runs, wall_s=time.perf_counter() - started, workers=args.workers)
    digest = lp.write_gz(Path(args.out), document)
    print(f"ranked {runs} runs in {document['wall_s']:.0f} s -> {args.out} (content sha256 {digest[:16]})")
    return 0


# --- families and tuning -------------------------------------------------------------------------------------


def family(cell: str, ranked: dict, thresholds) -> list[dict]:
    """Every cell gets the same number of candidates: its fixed anchors (always precise, always fast and, with
    refinement, always progressive), then the base anchor's table switching the first k ranked keys to their
    best alternatives, k = 1, 2, ... (STUDY-002's legal-history construction, with the symbol in the key when
    the cell delivers one)."""
    actions, info = cell_parts(cell)
    entries = [{"index": i, "kind": "anchor", "action": a,
                "method": cell_method(cell, anchor_policy(a), thresholds)} for i, a in enumerate(ACTION_SETS[actions])]
    base, ranking = ranked["base"], ranked["ranking"]
    for k in range(1, BUDGET["candidates"] - len(entries) + 1):
        switched = [[item["key"], item["alternative"]] for item in ranking[:k]]
        entries.append({"index": len(entries), "kind": "table", "k": k, "base": base, "actions": switched,
                        "method": cell_method(cell, table_policy(info, base, switched), thresholds)})
    return entries


def capability(cell: str, entry: dict, groups: int) -> dict:
    """What a candidate can react to, read from its rule: the delivered symbol (two keys with the same history
    part and different symbols take different actions), the legal history (two history parts differ), and
    progressive readiness (it takes the progressive action somewhere)."""
    actions, info = cell_parts(cell)
    if entry["kind"] == "anchor":
        return {"symbol": False, "history": False, "readiness": entry["action"] == "progressive", "example": None}
    mapping = dict((key, action) for key, action in entry["actions"])
    parts = [f"g{g}" for g in range(groups)]
    for name, cuts in HISTORY_CUTS:
        parts = [f"{p}|{name}:{c}" for p in parts for c in range(len(cuts) + 1)]
    symbols = range(3) if INFOS[info]["split"] == "symbol" else [None]
    act = lambda part, s: mapping.get(part if s is None else f"{part}|symbol:{s}", entry["base"])
    example = None
    for part in parts:
        taken = {s: act(part, s) for s in symbols}
        if len(set(taken.values())) > 1:
            example = {"history": part, "actions_by_symbol": taken}
            break
    by_history = {tuple(act(part, s) for s in symbols) for part in parts}
    used = set(mapping.values()) | {entry["base"]}
    return {"symbol": example is not None, "history": len(by_history) > 1, "readiness": "progressive" in used,
            "example": example}


def command_tune(args: argparse.Namespace) -> int:
    source, started = run_digest(), time.perf_counter()
    rank = lp.read_gz(Path(args.rank))
    if rank["source_sha256"] != source:
        raise SystemExit("the code changed since ranking; rank again before tuning")
    main = main_condition()
    config_dict, namespace = config_to_dict(main["config"]), NAMESPACES["tune"]
    episodes = list(range(BUDGET["tune_episodes"]))
    families = {cell: family(cell, rank["cells"][cell], main["thresholds_us"]) for cell in CELLS}
    tasks = [_task([cell, entry["index"], e], config_dict, namespace, main["name"], e, entry["method"],
                   keep=["cost", "ledger", "counts", "diagnostics"], diagnose=True)
             for cell in CELLS for entry in families[cell] for e in episodes]
    runs = {tuple(r["key"]): r for r in run_pool(tasks, args.workers, {"ladder": str(PROFILE_PATH)})}
    run_unchanged(source)
    document = {"condition": {k: v for k, v in main.items() if k != "config"}, "namespace": namespace,
                "episodes": episodes, "budget": BUDGET, "history_cuts": HISTORY_CUTS, "infos": INFOS,
                "action_sets": ACTION_SETS, "source_sha256": source, "rank_sha256": sha256_file(Path(args.rank)),
                "cells": {}}
    for cell in CELLS:
        entries = families[cell]
        for entry in entries:
            mine = [runs[(cell, entry["index"], e)] for e in episodes]
            entry["costs"] = [r["cost"] for r in mine]
            entry["mean_J"] = _mean(entry["costs"])
            entry["capability"] = capability(cell, entry, main["config"].groups)
            counts: dict = {}
            for r in mine:
                for key, value in r["diagnostics"]["counts"].items():
                    if key.startswith(("frames|", "message_changed|", "sent|")):
                        counts[key] = counts.get(key, 0) + value
            entry["triggered"] = counts
        selected = min(entries, key=lambda x: (x["mean_J"], x["index"]))
        document["cells"][cell] = {"candidates": entries, "selected": selected["index"],
                                   "family_capability": {k: any(e["capability"][k] for e in entries)
                                                         for k in ("symbol", "history", "readiness")}}
        print(f"{cell:24s} selected {selected['index']:2d} ({selected['kind']}"
              f"{'' if selected['kind'] == 'anchor' else ' k=' + str(selected['k'])}) mean J {selected['mean_J']:.5f}; "
              f"anchors {[round(e['mean_J'], 4) for e in entries if e['kind'] == 'anchor']}", flush=True)
    document.update(runs=len(tasks), wall_s=time.perf_counter() - started, workers=args.workers)
    digest = lp.write_gz(Path(args.out), document)
    print(f"tuned {len(tasks)} runs in {document['wall_s']:.0f} s -> {args.out} (content sha256 {digest[:16]})")
    return 0


# --- arms, contrasts and the pilot -------------------------------------------------------------------------

# Paired episode contrasts J(first) - J(second): positive favours the second arm.
PRIMARY = [["V_exclusive", "exclusive-silent", "exclusive-quantized"],
           ["V_progressive", "progressive-silent", "progressive-quantized"]]
SECONDARY = [
    ["content_exclusive", "exclusive-null", "exclusive-quantized"],
    ["occupancy_exclusive", "exclusive-silent", "exclusive-null"],
    ["content_progressive", "progressive-null", "progressive-quantized"],
    ["occupancy_progressive", "progressive-silent", "progressive-null"],
    ["free_value_exclusive", "exclusive-silent", "exclusive-free"],
    ["free_value_progressive", "progressive-silent", "progressive-free"],
    ["refinement_silent", "exclusive-silent", "progressive-silent"],
    ["refinement_quantized", "exclusive-quantized", "progressive-quantized"],
    ["silent_rule_vs_always_precise", "always_precise", "exclusive-silent"],
    ["progressive_rule_vs_always_progressive", "always_progressive", "progressive-silent"],
    ["anchor_vs_working_point", "anchor_precise", "always_precise"],
]
ARMS = CELLS + list(REFERENCES)


def arm_specs(tuning: dict, main: dict) -> dict:
    """arm -> its method and profile: every cell's selected candidate, then the references."""
    arms = {}
    for cell in CELLS:
        entry = tuning["cells"][cell]
        arms[cell] = {"method": entry["candidates"][entry["selected"]]["method"], "profile": "ladder",
                      "candidate": entry["selected"]}
    for name, spec in REFERENCES.items():
        method = cell_method(spec["cell"], anchor_policy(spec["action"]), main["thresholds_us"])
        method["name"] = name
        arms[name] = {"method": method, "profile": spec["profile"], "candidate": None}
    return arms


def contrast_values(costs: dict, episodes: list) -> dict:
    """Every contrast's paired values over ``episodes``; I = V_exclusive - V_progressive per episode."""
    out = {}
    for name, first, second in PRIMARY + SECONDARY:
        out[name] = [costs[first][e] - costs[second][e] for e in episodes]
    out["I"] = [a - b for a, b in zip(out["V_exclusive"], out["V_progressive"])]
    return out


def episodes_needed(sds: dict) -> dict:
    """The smallest n whose Bonferroni-adjusted t half-width reaches the target for each primary spread."""
    rule = SAMPLE_SIZE
    needed = {name: stats.episodes_for_half_width(max(sd, 1e-9), rule["target_half_width"], rule["level"],
                                                  cap=rule["max"]) for name, sd in sds.items()}
    return {"by_contrast": needed, "episodes": max([rule["min"], *needed.values()])}


def command_pilot(args: argparse.Namespace) -> int:
    source, started = run_digest(), time.perf_counter()
    tuning = lp.read_gz(Path(args.tuning))
    if tuning["source_sha256"] != source:
        raise SystemExit("the code changed since tuning; tune again before the pilot")
    main = main_condition()
    arms = arm_specs(tuning, main)
    config_dict, namespace = config_to_dict(main["config"]), NAMESPACES["pilot"]
    episodes = list(range(BUDGET["pilot_episodes"]))
    tasks = [_task([arm, e], config_dict, namespace, main["name"], e, spec["method"], profile=spec["profile"],
                   keep=["cost", "ledger", "counts", "diagnostics"], diagnose=True)
             for arm, spec in arms.items() for e in episodes]
    runs = run_pool(tasks, args.workers, PROFILES)
    run_unchanged(source)
    costs = {arm: {r["key"][1]: r["cost"] for r in runs if r["key"][0] == arm} for arm in arms}
    values = contrast_values(costs, episodes)
    intervals = {name: stats.mean_interval(v, LEVEL).as_dict() for name, v in values.items()}
    primary = ("V_exclusive", "V_progressive", "I")
    size = episodes_needed({name: intervals[name]["sd"] for name in primary})
    document = {"condition": {k: v for k, v in main.items() if k != "config"}, "namespace": namespace,
                "episodes": episodes, "arms": arms, "source_sha256": source,
                "tuning_sha256": sha256_file(Path(args.tuning)), "sample_size_rule": SAMPLE_SIZE,
                "intervals": intervals, "sample_size": size,
                "arm_means": {arm: _mean(c.values()) for arm, c in costs.items()},
                "per_run_wall_s": _mean(r["wall_s"] for r in runs),
                "peak_worker_memory_mb": max((r["peak_memory_mb"] or 0) for r in runs),
                "runs": [{"arm": r["key"][0], "episode": r["key"][1], "cost": r["cost"], "ledger": r["ledger"],
                          "counts": r["counts"], "diagnostics": r["diagnostics"]} for r in runs],
                "wall_s": time.perf_counter() - started, "workers": args.workers}
    digest_ = lp.write_gz(Path(args.out), document)
    for name in primary:
        entry = intervals[name]
        print(f"{name:14s} mean {entry['mean']:+.5f} sd {entry['sd']:.5f} -> {size['by_contrast'][name]} episodes")
    print(f"held-out episodes {size['episodes']}; pilot {len(runs)} runs in {document['wall_s']:.0f} s "
          f"-> {args.out} (content sha256 {digest_[:16]})")
    return 0


# --- the frozen protocol and the held-out runs ---------------------------------------------------------------

DEFINITIONS = {
    "question": "At the main condition, how does allowing the leader to refine the same frame while it waits for its "
                "grant change the net value of paid quantized queue feedback relative to the strongest silent rule "
                "on the legal history?",
    "cells": "two action sets (exclusive: fast or precise; progressive: also the coarse result first, replaced in place "
             "by its refinement if that is ready no later than the start of the data frame) times four information "
             "arms (silent; null: the quantized broadcast's airtime and timing with a constant symbol; quantized: the "
             "registered remaining airtime against two thresholds, paid; free: the same symbol at no airtime, a "
             "diagnostic). Dark frames take the precise path in every arm",
    "families": "every cell has 14 candidates evaluated on the same tuning episodes: its fixed anchors (always "
                "precise, always fast and, with refinement, always progressive), then tables on STUDY-002's legal "
                "history key (plus the delivered symbol where the cell has one) that switch the first k keys, ranked "
                "by forced-branch D on the ranking episodes, from the best anchor to their best alternative action. "
                "The candidate with the lowest mean J is selected, ties to the lower index",
    "primary": "per paired held-out episode V_r = J(r silent) - J(r quantized) for r exclusive and progressive, and "
               "I = V_exclusive - V_progressive; the selected silent rule is each action set's main baseline",
    "decomposition": "content_r = J(r null) - J(r quantized), occupancy and policy response_r = J(r silent) - "
                     "J(r null); content_r + occupancy_r = V_r per episode, checked",
    "intervals": "two-sided t intervals over independent episodes; primary verdicts use Bonferroni-adjusted level "
                 "1 - 0.05/3 over V_exclusive, V_progressive and I, which are also reported at 95%; secondary contrasts "
                 "are descriptive at 95%",
    "H2": "the primary V of H2 is V_exclusive at the main condition, V_progressive the second: a meaningful net gain "
          "when the adjusted lower bound exceeds delta_J = 0.05, not supported at that size when the adjusted upper "
          "bound is below 0.05, undecided otherwise. Its antecedent (median opportunity interval of the same order as "
          "the direct precise minus coarse service time, ratio in [1/3, 3]) is reported from the opportunity "
          "statistics: when it fails the condition is marked not covered",
    "H3": "the sign of I: positive when the adjusted lower bound exceeds 0, negative when the adjusted upper bound is "
          "below 0, undecided otherwise. Practical size is reported apart against delta_J: meaningful beyond +-0.05, "
          "equivalent when the adjusted interval lies inside (-0.05, 0.05). Positive evidence also needs the main "
          "condition to meet the low-increment definition and the overlap condition, re-measured on the held-out "
          "progressive silent arm's frames",
    "labels": "equivalent: the adjusted interval inside (-delta, delta); insufficient precision: the adjusted interval "
              "contains 0 and reaches beyond +-delta; condition not covered: the hypothesis's antecedent fails",
    "action_coverage": "if neither the silent nor the quantized frozen rule of the progressive set ever takes the "
                       "progressive action, I is read with the held-out action shares and resource ledgers",
    "pairing": "every arm runs the same scenario episodes: disturbances, zone maps, background arrivals and frame "
               "draws are derived from the namespace, condition, episode and event identity, so each arm meets the "
               "same exogenous samples and makes its own queues",
    "sample_size": "n = max(200, the smallest n whose Bonferroni-adjusted half-width reaches delta_J / 4 = 0.0125 for "
                   "each primary contrast's pilot spread), at most 2000; fixed in advance, no interim look",
    "failures": "a run that raises or yields no finite cost is kept as a failed record; its episode leaves every paired "
                "contrast, and the analysis reports the arms as incomplete",
    "integrity": "the analysis stops without output when a record names another protocol, run digest, namespace, arm, "
                 "method or configuration, or when a planned run is missing, repeated or joined by an unplanned one",
    "subsets": "closed-loop effects use every planned episode; subsets by refinement use are interpretation only",
    "time": "sensing times are this machine's wall-clock measurements, scaled by the main condition's processor "
            "factor; every closed-loop quantity is virtual time",
}


def build_protocol(tuning: dict, pilot: dict, main: dict, *, workers: int, memory_limit_mb: int,
                   namespace: str = NAMESPACES["heldout"], episodes: int | None = None, commit: str | None = None) -> dict:
    arms = arm_specs(tuning, main)
    n = pilot["sample_size"]["episodes"] if episodes is None else episodes
    selection = read_json(SELECTION_PATH)
    runs = n * len(arms)
    return {
        "study": "STUDY-003", "schema_version": 1,
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task": "docs/work/STUDY-003.md", "sensing_plan": str(PLAN_PATH).replace("\\", "/"),
        "main_condition": {"name": main["name"], "spec": main["spec"], "thresholds_us": main["thresholds_us"],
                           "status": main["status"], "config": config_to_dict(main["config"])},
        "working_point": selection["working_point"],
        "arms": arms, "arm_order": ARMS, "cells": CELLS, "references": REFERENCES,
        "contrasts": {"primary": PRIMARY + [["I", "V_exclusive", "V_progressive"]], "secondary": SECONDARY},
        "metric": {"name": "J", "delta_J": DELTA_J, "level": LEVEL, "secondary_level": 0.95},
        "sample_size": {"rule": SAMPLE_SIZE, "pilot": pilot["sample_size"], "episodes": n},
        "heldout": {"namespace": namespace, "episodes": [0, n], "diagnose": True},
        "budget": BUDGET, "namespaces": NAMESPACES, "window": WINDOW, "history_cuts": HISTORY_CUTS,
        "infos": INFOS, "action_sets": ACTION_SETS, "definitions": DEFINITIONS,
        "tuning_choices": {cell: {"candidate": tuning["cells"][cell]["selected"],
                                  "mean_J": tuning["cells"][cell]["candidates"][tuning["cells"][cell]["selected"]]["mean_J"],
                                  "family_capability": tuning["cells"][cell]["family_capability"]} for cell in CELLS},
        "inputs": {"run_sha256": run_digest(), "source_sha256": source_digest(), "source_commit": commit,
                   "plan_sha256": sha256_file(PLAN_PATH), "measurement_sha256": sha256_file(MEASUREMENT_PATH),
                   "selection_sha256": sha256_file(SELECTION_PATH), "profile_sha256": sha256_file(PROFILE_PATH),
                   "profile_version": read_json(PROFILE_PATH)["version"],
                   "anchor_profile_sha256": sha256_file(ANCHOR_PROFILE_PATH),
                   "opportunity_sha256": sha256_file(OPPORTUNITY_PATH), "rank_sha256": sha256_file(RANK_PATH),
                   "tuning_sha256": sha256_file(TUNING_PATH), "pilot_sha256": sha256_file(PILOT_PATH)},
        "resources": {"workers": workers, "memory_limit_mb": memory_limit_mb, "runs": runs,
                      "pilot_per_run_wall_s": pilot["per_run_wall_s"],
                      "pilot_peak_worker_memory_mb": pilot["peak_worker_memory_mb"],
                      "heldout_wall_estimate_s": runs * pilot["per_run_wall_s"] / workers},
        "analysis_entry": ["python -B tools/run_study3.py heldout --workers 8",
                           "python -B tools/run_study3.py analyze",
                           "python -B tools/run_study3.py tables",
                           "python -B tools/run_study3.py figures"],
    }


def command_freeze(args: argparse.Namespace) -> int:
    tuning, pilot = lp.read_gz(TUNING_PATH), lp.read_gz(PILOT_PATH)
    if tuning["source_sha256"] != run_digest() or pilot["source_sha256"] != run_digest():
        raise SystemExit("the code that runs episodes changed since tuning or the pilot")
    if pilot["tuning_sha256"] != sha256_file(TUNING_PATH):
        raise SystemExit("the pilot ran other selected rules than the tuning file holds")
    inputs = [PLAN_PATH, MEASUREMENT_PATH, SELECTION_PATH, PROFILE_PATH, OPPORTUNITY_PATH, RANK_PATH, TUNING_PATH,
              PILOT_PATH]
    if not args.allow_uncommitted and (not committed(*inputs) or git("status", "--porcelain", "--", "src", "tools")):
        raise SystemExit("commit the code and every calibration input before freezing")
    commit = None if args.allow_uncommitted else git("rev-parse", "HEAD")
    protocol = build_protocol(tuning, pilot, main_condition(), workers=args.workers,
                              memory_limit_mb=args.memory_limit_mb, commit=commit)
    write_json(PROTOCOL_PATH, protocol)
    print(f"protocol -> {PROTOCOL_PATH} sha256 {sha256_file(PROTOCOL_PATH)}: {protocol['resources']['runs']} runs, "
          f"about {protocol['resources']['heldout_wall_estimate_s'] / 60:.0f} min at {args.workers} workers")
    return 0


def load_protocol(require_commit: bool) -> tuple[dict, str, dict]:
    protocol = read_json(PROTOCOL_PATH)
    commits = {"freeze_commit": None, "head_commit": None}
    if require_commit:
        if git("status", "--porcelain", "--", str(PROTOCOL_PATH), str(PROFILE_PATH), str(ANCHOR_PROFILE_PATH), "src",
               "tools"):
            raise ValueError("commit the protocol, the profiles and the code before running held-out episodes")
        commits["freeze_commit"] = git("log", "-n", "1", "--format=%H", "--", str(PROTOCOL_PATH))
        if not commits["freeze_commit"]:
            raise ValueError("the protocol has never been committed")
        commits["head_commit"] = git("rev-parse", "HEAD")
    if run_digest() != protocol["inputs"]["run_sha256"]:
        raise ValueError("the code that runs episodes differs from the code the protocol froze")
    for key, path in (("profile_sha256", PROFILE_PATH), ("anchor_profile_sha256", ANCHOR_PROFILE_PATH)):
        if sha256_file(path) != protocol["inputs"][key]:
            raise ValueError(f"{path} differs from the one the protocol froze")
    spec = protocol["main_condition"]
    if config_to_dict(condition_config(BASE, spec["spec"])) != spec["config"]:
        raise ValueError("the main condition's configuration differs from the frozen one")
    return protocol, sha256_file(PROTOCOL_PATH), commits


OUTCOME_KEYS = ("episode", "status", "cost", "group_costs", "metrics", "counts", "ledger", "diagnostics", "error",
                "method_sha256", "config_sha256")


def outcomes_digest(records: list[dict]) -> str:
    """Digest of what the runs produced, without wall time, memory or run id, in episode order."""
    rows = sorted(({key: record.get(key) for key in OUTCOME_KEYS} for record in records), key=lambda r: r["episode"])
    return digest(rows)


def run_heldout(protocol: dict, protocol_sha: str, commits: dict, workers: int, out: Path, *, run_id: str) -> dict:
    """Every planned (arm, episode) of ``protocol['heldout']``, failures kept; one compressed file per arm."""
    held = protocol["heldout"]
    first, last = held["episodes"]
    config = protocol["main_condition"]["config"]
    condition = protocol["main_condition"]["name"]
    tasks = [_task([arm, e], config, held["namespace"], condition, e, protocol["arms"][arm]["method"],
                   profile=protocol["arms"][arm]["profile"], keep=["cost", "group_costs", "metrics", "counts", "ledger",
                                                                     "diagnostics"], diagnose=held["diagnose"])
             for arm in protocol["arm_order"] for e in range(first, last)]
    started = time.perf_counter()
    runs = run_pool(tasks, workers, PROFILES, allow_failures=True)
    wall = time.perf_counter() - started
    run_unchanged(protocol["inputs"]["run_sha256"])
    manifest = {"protocol_sha256": protocol_sha, **commits,
                "run_id": run_id, "run_sha256": run_digest(), "source_sha256": source_digest(),
                "namespace": held["namespace"], "episodes": [first, last], "runs": len(runs),
                "failed_runs": sum(r["status"] != "ok" for r in runs), "workers": workers, "wall_s": wall,
                "peak_worker_memory_mb": max((r["peak_memory_mb"] or 0) for r in runs),
                "python": platform.python_version(), "platform": platform.platform(), "arms": {}}
    for arm in protocol["arm_order"]:
        method = protocol["arms"][arm]["method"]
        records = []
        for r in (r for r in runs if r["key"][0] == arm):
            record = {"episode": r["key"][1], "status": r["status"], "method_sha256": digest(method),
                      "config_sha256": digest(config), "wall_s": r["wall_s"], "peak_memory_mb": r["peak_memory_mb"]}
            if r["status"] == "ok":
                record.update({key: r[key] for key in ("cost", "group_costs", "metrics", "counts", "ledger",
                                                       "diagnostics")})
            else:
                record["error"] = r["error"]
            records.append(record)
        document = {"protocol_sha256": protocol_sha, "run_sha256": manifest["run_sha256"], "run_id": run_id,
                    "arm": arm, "namespace": held["namespace"], "condition": condition, "records": records}
        content = lp.write_gz(out / f"{arm}.json.gz", document)
        manifest["arms"][arm] = {"file_sha256": sha256_file(out / f"{arm}.json.gz"), "content_sha256": content,
                                 "outcomes_sha256": outcomes_digest(records), "runs": len(records),
                                 "failed": sum(r["status"] != "ok" for r in records)}
    write_json(out / "manifest.json", manifest)
    return manifest


def command_heldout(args: argparse.Namespace) -> int:
    protocol, protocol_sha, commits = load_protocol(require_commit=not args.allow_uncommitted)
    out = Path(args.out)
    manifest = run_heldout(protocol, protocol_sha, commits, args.workers, out, run_id=uuid.uuid4().hex)
    print(f"{manifest['runs']} held-out runs, {manifest['failed_runs']} failed, in {manifest['wall_s']:.0f} s -> {out}")
    return 0


def command_dry_run(args: argparse.Namespace) -> int:
    """The held-out stage and its analysis on spare episodes of another namespace, before freezing."""
    from . import study3_analysis as analysis

    tuning, pilot = lp.read_gz(TUNING_PATH), lp.read_gz(PILOT_PATH)
    protocol = build_protocol(tuning, pilot, main_condition(), workers=args.workers, memory_limit_mb=0,
                              namespace=NAMESPACES["dry_run"], episodes=BUDGET["dry_run_episodes"])
    out = Path(args.out)
    write_json(out / "protocol.json", protocol)
    protocol_sha = sha256_file(out / "protocol.json")
    manifest = run_heldout(protocol, protocol_sha, {"freeze_commit": None, "head_commit": None}, args.workers, out,
                           run_id="dry-run")
    results = analysis.analyze(protocol, protocol_sha, out)
    write_json(out / "results.json", results)
    print(f"dry run: {manifest['runs']} runs in {manifest['wall_s']:.0f} s; analysis of "
          f"{results['episodes']['complete']} complete episodes -> {out}")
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
    p = commands.add_parser("rank", help="forced branches on each cell's best anchor; rank the history keys")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(RANK_PATH))
    p.set_defaults(run=command_rank)
    p = commands.add_parser("tune", help="evaluate every cell's candidates on the tuning episodes")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--rank", default=str(RANK_PATH))
    p.add_argument("--out", default=str(TUNING_PATH))
    p.set_defaults(run=command_tune)
    p = commands.add_parser("pilot", help="run the selected rules and references on fresh episodes; sample size")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tuning", default=str(TUNING_PATH))
    p.add_argument("--out", default=str(PILOT_PATH))
    p.set_defaults(run=command_pilot)
    p = commands.add_parser("dry-run", help="rehearse the held-out stage and its analysis on spare episodes")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(RUNS_DIR / "dryrun"))
    p.set_defaults(run=command_dry_run)
    p = commands.add_parser("freeze", help="write protocol.json; commit it before the held-out runs")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--memory-limit-mb", type=int, default=8192)
    p.add_argument("--allow-uncommitted", action="store_true", help="for tests only: skip the commit check")
    p.set_defaults(run=command_freeze)
    p = commands.add_parser("heldout", help="run the frozen arms on the held-out episodes")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(HELDOUT_DIR))
    p.add_argument("--allow-uncommitted", action="store_true", help="for tests only: skip the commit check")
    p.set_defaults(run=command_heldout)
    try:
        # Analysis, tables, figures and replays live in a module that cannot change a run.
        from . import study3_analysis
    except ImportError:
        study3_analysis = None
    if study3_analysis is not None:
        study3_analysis.register(commands)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
