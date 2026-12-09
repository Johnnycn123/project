"""Conditional action ranking (STUDY-002).

A decision opportunity is one leader's decision at one tick of a baseline episode. Forcing the fast path
there, from the same prefix, and comparing the cost over a fixed window of later control ticks with the
baseline's precise choice gives the paired single-decision difference D = J(fast) - J(precise), summed over
all groups' stage costs in the window. The baseline always takes the precise path, so its own run is the
precise branch.

This module holds the pieces every stage shares: which opportunities are eligible, the legal-history
features a stratum may read, the evaluation-only backlog, the window cost, and the parallel workers that
run baselines and forced branches. Statistics live in ``conditional_stats``.
"""

from __future__ import annotations

import json
import multiprocessing
import time
from pathlib import Path

from .calibration import ServiceProfile
from .enumeration import Action
from .fleet import (FleetConfig, LocalView, Method, legal_features, make_scenario, redraw_unseen,
                    resample_background, run_episode)
from .numeric import ordered_sum
from .study import _peak_memory_mb, config_from_dict, method_from_dict

_PROFILE: ServiceProfile | None = None


def eligibility(decision: dict, config: FleetConfig, window: int) -> str | None:
    """Why an opportunity cannot be branched, or None: a CPU-skipped frame has no decision, a dark frame
    always takes the precise path, warm-up ticks are not charged, and the window must fit the episode."""
    if decision["skipped"]:
        return "cpu_skip"
    if decision["dark"]:
        return "dark"
    if decision["tick"] < config.warmup_ticks:
        return "warmup"
    if decision["tick"] + window >= config.ticks:
        return "end"
    return None


def window_cost(stage_costs, warmup_ticks: int, tick: int, window: int) -> float:
    """All groups' stage costs over the control ticks tick+1 .. tick+window, which a result of the
    decision at ``tick`` can affect first."""
    first = tick + 1 - warmup_ticks
    return ordered_sum(ordered_sum(costs[first:first + window]) for costs in stage_costs)


def smoothed_delay(delays, alpha: float = 0.5) -> float:
    """The silent history rule's signal: exponential smoothing of the recent grant delays."""
    signal = 0.0
    for delay in delays:
        signal = alpha * delay + (1 - alpha) * signal
    return signal


def local_view(decision: dict) -> LocalView:
    """The view a rule reads at a recorded decision, rebuilt from the record. ``light`` is the frame's
    simulated light level, augmented information that only the frozen table rules read."""
    view = decision["view"]
    return LocalView(decision["sample_us"], decision["dark"], tuple(view["grant_delays_us"]),
                     None if view["feedback"] is None else tuple(view["feedback"]), view["cpu_backlog_us"], None,
                     decision["group"], (decision.get("bin") or "").split("-")[0], view["last_grant_us"],
                     view["last_ack_us"], view["outstanding"], view["data_started"], view["held"])


def features(decision: dict) -> dict:
    """What a stratum may read: functions of the leader's own legal history at the decision."""
    return legal_features(local_view(decision))


# --- parallel runs ---------------------------------------------------------------------------------


def _init(profile_path: str) -> None:
    global _PROFILE
    _PROFILE = ServiceProfile(json.loads(Path(profile_path).read_text(encoding="utf-8")))


def _scenario(task: dict, config: FleetConfig):
    scenario = make_scenario(config, task["namespace"], task["condition"], task["episode"])
    if task.get("resample"):
        scenario = resample_background(config, scenario, task["resample"]["after_us"], task["resample"]["key"])
    if task.get("redraw"):
        redraw = task["redraw"]
        scenario = redraw_unseen(config, scenario, redraw["group"], redraw["after_us"], redraw["decision_tick"],
                                 redraw["key"])
    return scenario


def _run(task: dict) -> dict:
    """One run: a recorded baseline when ``forced`` is empty, otherwise one forced branch stopped at the
    end of its window. Returns what the analysis needs, or the error of a failed run, with its wall time
    and the worker's peak memory."""
    started = time.perf_counter()
    try:
        config = config_from_dict(task["config"])
        method: Method = method_from_dict(task["method"])
        forced = {(g, k): Action(a) for g, k, a in task.get("forced", ())}
        record = task.get("record", True)
        result = run_episode(config, _scenario(task, config), method, _PROFILE, record=record, forced=forced,
                             stop_tick=task.get("stop_tick"))
        decisions = result.decisions
        if task.get("pick"):
            # A branch needs one decision record back, not the whole table.
            wanted = tuple(task["pick"])
            decisions = [d for d in decisions if (d["group"], d["tick"]) == wanted]
        out = {"key": task["key"], "status": "ok", "cost": result.cost, "decisions": decisions,
               "stage_costs": result.stage_costs, "ledger": result.ledger, "counts": result.counts}
    except Exception as error:  # noqa: BLE001 - a failed run is a record, decided on by the frozen rule
        out = {"key": task["key"], "status": "failed", "error": f"{type(error).__name__}: {error}"}
    out["wall_s"] = time.perf_counter() - started
    out["peak_memory_mb"] = _peak_memory_mb()
    return out


def run_pool(tasks: list[dict], workers: int, profile_path: Path, *, allow_failures: bool = False) -> list[dict]:
    """Run tasks in task order. Stages before the frozen protocol stop at the first failed run; held-out
    stages keep failed runs as records for the frozen failure rule."""
    if workers <= 1:
        _init(str(profile_path))
        results = [_run(t) for t in tasks]
    else:
        context = multiprocessing.get_context("spawn")
        with context.Pool(workers, initializer=_init, initargs=(str(profile_path),)) as pool:
            results = pool.map(_run, tasks, chunksize=1)
    failed = [r for r in results if r["status"] != "ok"]
    if failed and not allow_failures:
        raise RuntimeError(f"{len(failed)} runs failed, first {failed[0]['key']}: {failed[0]['error']}")
    return results


# --- strata, backlog classes and the branching plan ----------------------------------------------------


def light(decision: dict) -> str:
    """The light level of the frame's condition bin, which the leader also writes into its message."""
    return decision["bin"].split("-")[0]


def stratum(decision: dict, spec: dict) -> tuple:
    """The history stratum of an opportunity under a frozen specification.

    ``spec`` may ask for the group (the leader's sampling phase), the frame's light level, and cut points of
    legal-history features; every part is a function of what the leader knows at the decision.
    """
    parts = []
    if spec.get("group"):
        parts.append(f"g{decision['group']}")
    if spec.get("light"):
        parts.append(light(decision))
    values = features(decision)
    for name, cuts in spec.get("cuts", {}).items():
        value = values[name]
        index = sum((value if value is not None else float("inf")) >= cut for cut in cuts)
        parts.append(f"{name}:{index}")
    return tuple(parts)


def strata(spec: dict) -> list[tuple]:
    """Every stratum a specification can produce, in a fixed order."""
    from itertools import product

    pieces = []
    if spec.get("group"):
        pieces.append([f"g{g}" for g in range(spec["groups"])])
    if spec.get("light"):
        pieces.append(["bright", "normal", "dim"])
    for name, cuts in spec.get("cuts", {}).items():
        pieces.append([f"{name}:{i}" for i in range(len(cuts) + 1)])
    return [tuple(p) for p in product(*pieces)]


def backlog_class(backlog_us: int, threshold_us: int) -> str:
    """The evaluation-only class of the true backlog at the decision."""
    return "high" if backlog_us >= threshold_us else "low"


def cell_counts(decisions, config: FleetConfig, window: int, spec: dict, threshold_us: int) -> tuple[dict, dict]:
    """Eligible opportunities per cell, and every opportunity's eligibility for the sample-flow table."""
    cells, flow = {}, {}
    for d in decisions:
        reason = eligibility(d, config, window) or "eligible"
        flow[reason] = flow.get(reason, 0) + 1
        if reason == "eligible":
            key = (stratum(d, spec), backlog_class(d["backlog"]["total_us"], threshold_us))
            cells.setdefault(key, []).append(d)
    return cells, flow


def plan_branches(decisions, config: FleetConfig, window: int, spec: dict, threshold_us: int, seed: object) -> dict:
    """One opportunity per non-empty cell, drawn uniformly with a seed derived from the episode."""
    import random

    cells, _ = cell_counts(decisions, config, window, spec, threshold_us)
    draw = random.Random(str(seed))
    return {cell: options[draw.randrange(len(options))] for cell, options in sorted(cells.items(), key=str)}


def paired_difference(baseline_costs, branch_costs, warmup_ticks: int, tick: int, window: int) -> float:
    return (window_cost(branch_costs, warmup_ticks, tick, window)
            - window_cost(baseline_costs, warmup_ticks, tick, window))
