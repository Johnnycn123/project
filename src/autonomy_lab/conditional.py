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
from pathlib import Path

from .calibration import ServiceProfile
from .enumeration import Action
from .fleet import FleetConfig, Method, make_scenario, resample_background, run_episode
from .study import config_from_dict, method_from_dict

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
    return sum(sum(costs[first:first + window]) for costs in stage_costs)


def smoothed_delay(delays, alpha: float = 0.5) -> float:
    """The silent history rule's signal: exponential smoothing of the recent grant delays."""
    signal = 0.0
    for delay in delays:
        signal = alpha * delay + (1 - alpha) * signal
    return signal


def features(decision: dict) -> dict:
    """What a stratum may read: functions of the leader's own legal history at the decision."""
    view = decision["view"]
    delays = view["grant_delays_us"]
    now = decision["sample_us"]
    return {"smoothed_delay_us": smoothed_delay(delays), "last_delay_us": delays[-1] if delays else None,
            "cpu_backlog_us": view["cpu_backlog_us"], "outstanding": view["outstanding"],
            "data_started": view["data_started"], "held": view["held"],
            "since_grant_us": None if view["last_grant_us"] is None else now - view["last_grant_us"],
            "since_ack_us": None if view["last_ack_us"] is None else now - view["last_ack_us"]}


# --- parallel runs ---------------------------------------------------------------------------------


def _init(profile_path: str) -> None:
    global _PROFILE
    _PROFILE = ServiceProfile(json.loads(Path(profile_path).read_text(encoding="utf-8")))


def _scenario(task: dict, config: FleetConfig):
    scenario = make_scenario(config, task["namespace"], task["condition"], task["episode"])
    if task.get("resample"):
        scenario = resample_background(config, scenario, task["resample"]["after_us"], task["resample"]["key"])
    return scenario


def _run(task: dict) -> dict:
    """One run: a recorded baseline when ``forced`` is empty, otherwise one forced branch stopped at the
    end of its window. Returns what the analysis needs and nothing of the node's view of the run."""
    config = config_from_dict(task["config"])
    method: Method = method_from_dict(task["method"])
    forced = {(g, k): Action(a) for g, k, a in task.get("forced", ())}
    result = run_episode(config, _scenario(task, config), method, _PROFILE, record=True, forced=forced,
                         stop_tick=task.get("stop_tick"))
    return {"key": task["key"], "cost": result.cost, "decisions": result.decisions, "stage_costs": result.stage_costs,
            "ledger": result.ledger, "counts": result.counts}


def run_pool(tasks: list[dict], workers: int, profile_path: Path) -> list[dict]:
    if workers <= 1:
        _init(str(profile_path))
        return [_run(t) for t in tasks]
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, initializer=_init, initargs=(str(profile_path),)) as pool:
        return pool.map(_run, tasks, chunksize=1)
