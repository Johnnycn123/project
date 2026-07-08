"""STUDY-002 command line: conditional action ranking under the same local information.

Stages and where their evidence goes:

* ``benchmark`` prints the hand-computable two-state cases the estimators are checked against.
* ``calibrate`` runs recorded silent baselines in the calibration namespace and branches a uniform sample of
  eligible decisions; ``calibration-summary`` judges windows, stratifications and the practical threshold on
  that sample; ``redraw`` pilots the full-history construction. Evidence goes to studies/study_002/calibration,
  bulk decision tables to runs/study_002/calibration.
* ``tune`` gives every rule family the same number of candidates, judged in closed loop on calibration
  episodes; ``freeze`` writes the protocol.
* ``heldout`` runs the frozen design in the namespace study002-heldout: design A (one branch per non-empty
  cell and episode), the full-history sample, and the selected rules over whole episodes. Episode records go
  to studies/study_002/heldout, bulk decision tables to runs/study_002/heldout.
* ``analyze`` rebuilds every estimate from the committed episode records; ``tables`` and ``figures`` render
  them; ``replay`` reruns one naturally sampled opportunity and checks it against its record.

Every stream comes from the namespaces study002-calibration and study002-heldout, unrelated to STUDY-001's.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import conditional as c
from . import conditional_stats as cs
from . import svgplot
from .fleet import Method, Policy
from .numeric import ordered_sum, reproduces
from .stats import mean_interval, t_quantile
from .study import (PROFILE_PATH, _peak_memory_mb, config_for, config_from_dict, config_to_dict, digest, git,
                    read_json, sha256_file, source_digest, unchanged, write_json)

STUDY_DIR = Path("studies") / "study_002"
RUNS_DIR = Path("runs") / "study_002"
PROTOCOL_PATH = STUDY_DIR / "protocol.json"
HELDOUT_DIR = STUDY_DIR / "heldout"
REVISION_DIR = STUDY_DIR / "revision"    # the corrections and comparisons after the 2026-12-08 review
STUDY_001_PROTOCOL = Path("studies") / "study_001" / "protocol.json"
CALIBRATION = "study002-calibration"
HELDOUT = "study002-heldout"
CONDITIONS = ("slow_cpu", "poisson")
WINDOWS = (5, 10, 20, 30)
DELTA_J = 0.05      # STUDY-001's frozen practical difference in J
CHUNK = 50          # recorded baselines held in memory at once
CALIBRATION_FILES = ("slow_cpu.json", "poisson.json", "summary.json", "full_history_pilot.json")

# Calibration-stage choices; ``freeze`` copies them into the protocol, where held-out stages read them.
DESIGN = {
    "window": 10,
    "spec": {"group": True, "light": True, "cuts": {"smoothed_delay_us": [700]}},
    "threshold_us": 1000,
    "classes": ["low", "high"],
    "tau": 0.06,
    "alpha": 0.05,
    "min_units": 10,
    "full_history": {"accepted": 24, "quota": 12, "cap": 96, "batch": 24, "min_draws": 8, "salt": "full-history"},
    "tuning": {"episodes": 60, "candidates": 12},
}
BUDGET = {"design_a_episodes": 400, "full_history_decisions": 120, "policy_episodes": 400, "verify_episodes": 10}

# Rule families compared with equal tuning opportunity. Each maps a key to fast or precise through a table;
# the key always holds the frozen stratum S of the leader's legal history.
FAMILIES = {
    "silent": {"feedback": "silent", "split": "", "oracle": False, "thresholds_us": [], "diagnostic": False,
               "reads": "the stratum of the leader's legal history; no broadcast"},
    "uninformative": {"feedback": "uninformative", "split": "", "oracle": False, "thresholds_us": [],
                      "diagnostic": False,
                      "reads": "the stratum, while the arbiter broadcasts a constant symbol of the quantized "
                               "broadcast's length before every sample, charged on the channel"},
    "quantized": {"feedback": "quantized", "split": "symbol", "oracle": False, "thresholds_us": [1000],
                  "diagnostic": False,
                  "reads": "the stratum and the latest broadcast symbol: whether the registered remaining "
                           "airtime is at least 1000 us when the broadcast starts, charged on the channel"},
    "free_q": {"feedback": "silent", "split": "queue", "oracle": True, "thresholds_us": [], "diagnostic": True,
               "reads": "the stratum and the true backlog class at the decision at no airtime; a diagnostic of "
                        "this family, not an upper bound"},
}

PROTOCOL_TEXT = {
    "question": "Under natural load, when does the hidden channel queue change the conditional expected cost "
                "ranking of the fast and precise paths, how much of the natural decision mass do such "
                "opportunities cover, and can legal, paid feedback improve closed-loop performance over whole "
                "episodes?",
    "opportunity": "one leader's decision at one tick of a recorded silent baseline episode: STUDY-001's frozen "
                   "r0_silent, which takes the precise path at every frame that is not dark",
    "eligibility": "cpu_skip (the overloaded processor dropped the frame, no decision), dark (always precise), "
                   "warmup (tick before the warm-up ends, not charged) and end (tick + window reaches the "
                   "horizon) are counted and excluded; every other opportunity is eligible",
    "D": "J_window(fast) - J_window(precise): from the same prefix the fast path is forced once at the "
         "opportunity, every other decision follows the silent rule, and all groups' stage costs over the "
         "control ticks k+1..k+W are summed; the baseline run is the precise branch. A single intervention, "
         "not a whole-episode rule",
    "window": "W = 10 control ticks: the smallest calibrated window whose mean D reaches 95% of the 30-tick "
              "mean in both conditions",
    "H": "the leader's policy-readable history: its last eight grant delays, its latest feedback symbol, its "
         "processor backlog, whether its image is dark and the image's light level, whether a transaction is "
         "outstanding, a data frame started or a message held, the times of its last grant and acknowledgement, "
         "and the digest of every channel event it observed (request starts, grants with their delays, data "
         "starts with the sent frame, acknowledgements, feedback symbols, published results)",
    "S": "group (sampling phase) x light level of the image (bright, normal, dim) x smoothed grant delay "
         "(alpha 0.5) below or at least 700 us, the slow_cpu calibration median rounded to 100 us: 18 strata, "
         "all functions of H",
    "Q": "class of the true channel backlog at the decision instant, in microseconds of airtime: the rest of the "
         "frame on the air, every registered frame waiting (grants, data and acknowledgements of transactions "
         "the arbiter registered, the leader's own included) and every request waiting to reach the arbiter "
         "(not registered). High when at least 1000 us, more than one and a half precise transactions of "
         "592 us; low otherwise. Recorded for evaluation only. The arbiter can register and broadcast only the "
         "registered part: the quantized feedback carries one bit of the registered remaining airtime (the "
         "frame on the air excluded) composed when the broadcast starts",
    "tau": "tau = 0.06 window-cost units: delta_J = 0.05 times the 1050 charged stage costs of an episode over "
           "the about 860 eligible opportunities per episode at W = 10 (calibration). A per-opportunity effect "
           "below tau cannot move J by delta_J even if every eligible opportunity switched",
    "estimands": "per condition and cell (s, q): mu(s, q) = E[D | S = s, Q = q] over natural opportunities; "
                 "the natural mass P(s, q) of eligible opportunities; per stratum, the natural share of each "
                 "class. A stratum's expected ranking is overturned by the hidden queue when mu(s, low) and "
                 "mu(s, high) have supported opposite signs",
    "statistics": "the episode is the unit. Design A draws one opportunity uniformly per non-empty cell and "
                  "episode; mu(s, q) is the ratio sum_e N_eq D_eq / sum_e N_eq with a linearised standard error "
                  "over episodes and a Student t interval with one less degree of freedom than the episodes "
                  "that reach the cell. Opportunities of one episode and suffixes of one prefix never count as "
                  "independent. The 36 cells of a condition form one family: Bonferroni level 1 - 0.05 / 36. "
                  "Conditions are separate families; slow_cpu is the main condition, poisson its control",
    "verdicts": "a cell with fewer than 10 episodes reads too few units (empty). Otherwise precise better when "
                "the interval lies above tau, fast better when below -tau, practically zero when inside "
                "(-tau, tau), undetermined otherwise. A stratum is confirmed when one class is precise better "
                "and the other fast better, excluded when both share a supported sign or either is practically "
                "zero, and possible otherwise. Masses of confirmed, possible and excluded strata carry 95% t "
                "intervals over episodes; the identifiable range of the overturned mass runs from the lower "
                "bound of the confirmed mass to the upper bound of the confirmed and possible mass",
    "full_history": "for one eligible opportunity drawn uniformly per episode, the unseen world is redrawn from "
                    "the registration of the leader's latest request: background arrivals, other groups' frame "
                    "draws, the leader's decided and later frames and every disturbance after the decision. "
                    "The leader's own earlier frames and every disturbance up to the decision are kept. A redraw "
                    "is accepted only if the leader's whole view and history digest are identical field by "
                    "field. Redraws run in batches until 24 are accepted and each backlog class has 12, or 96 "
                    "are tried. The first 24 accepted draws estimate the class shares and the overall mean; the "
                    "first 12 of each class estimate the class means. The construction conditions on more than "
                    "H, never on less, so its cells are positive-probability sets of worlds sharing H. "
                    "Bonferroni across decisions and classes; a class needs 8 draws",
    "policies": "every family gets the same 12 candidates: fast exactly at the first k keys (k = 0..11) ranked "
                "by their calibration mean D, most favourable to fast first; the candidate with the lowest mean "
                "J on calibration episodes 0..59 is selected. Selected rules run whole episodes on held-out "
                "episodes, every broadcast charged, paired by scenario with always precise. Rules that coincide "
                "with an earlier rule are checked on the first 10 episodes and their results reused",
    "policy_verdicts": "a paired contrast J(reference) - J(rule) is practically equivalent when its 95% t "
                       "interval lies within (-delta_J, delta_J), a gain when its lower bound exceeds 0, a loss "
                       "when its upper bound is below 0, inconclusive otherwise",
    "seed_derivation": "SHA-256 of 'namespace/condition/episode/stream/...' as in STUDY-001; branch plans draw "
                       "with random.Random('study002-heldout/<condition>/<episode>/design-a'), full-history "
                       "choices with '.../full-history', redraws with keys 'full-history/<draw>'",
    "failures": "a run that raises or yields no finite cost is kept as a failed record. A failed baseline or "
                "branch removes its episode from design A, a failed redraw removes its decision from the "
                "full-history sample, and a failed policy run removes its episode from every paired policy "
                "contrast of that condition; planned, complete and failed counts are reported and every "
                "verdict of that condition reads incomplete",
    "integrity": "analysis stops without output when a record names another protocol or code digest, stage, "
                 "condition or namespace; when a planned episode, decision or rule run is missing, repeated or "
                 "joined by an unplanned one; when an episode's branches differ from its non-empty cells; when a "
                 "branch did not force the fast path from the baseline's own history; when a redraw shows "
                 "another history; or when a reused rule failed its equivalence check",
}


def silent_method(condition: str = "slow_cpu") -> dict:
    """STUDY-001's frozen silent arm: the baseline whose visits define the natural opportunities."""
    return read_json(STUDY_001_PROTOCOL)["arms"][condition]["r0_silent"]


def compact(decision: dict) -> dict:
    """What later stages read of a decision: identity, eligibility inputs, legal features, backlog, history."""
    return {"group": decision["group"], "tick": decision["tick"], "sample_us": decision["sample_us"],
            "dark": decision["dark"], "skipped": decision["skipped"], "bin": decision.get("bin"),
            "view": decision.get("view"), "history": decision.get("history"), "backlog": decision.get("backlog")}


def identity(decision: dict) -> dict:
    """The leader's whole legal view at a decision, which a redraw must leave unchanged field by field: what
    its rule reads, the frame's light and darkness, and the digest of every channel event it has observed."""
    return {"view": dict(decision["view"], bin=decision["bin"], dark=decision["dark"]), "history": decision["history"]}


def write_gz(path: Path, document: object) -> str:
    """Write canonical JSON compressed; return the SHA-256 of the uncompressed text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(gzip.compress(data, mtime=0))
    return hashlib.sha256(data).hexdigest()


def table_digest(decisions: list[dict]) -> str:
    return hashlib.sha256(json.dumps([compact(d) for d in decisions], sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def run_baselines(condition: str, namespace: str, episodes, workers: int) -> dict:
    config = config_for(condition)
    tasks = [{"key": e, "config": config_to_dict(config), "namespace": namespace, "condition": condition,
              "episode": e, "method": silent_method()} for e in episodes]
    return {r["key"]: r for r in c.run_pool(tasks, workers, PROFILE_PATH)}


def run_branches(condition: str, namespace: str, chosen: list[tuple[int, dict]], window: int, workers: int) -> list[dict]:
    """Force the fast path at each chosen (episode, decision) and stop once the window has closed."""
    config = config_for(condition)
    tasks = [{"key": (e, d["group"], d["tick"]), "config": config_to_dict(config), "namespace": namespace,
              "condition": condition, "episode": e, "method": silent_method(),
              "forced": [(d["group"], d["tick"], "fast")], "stop_tick": d["tick"] + window + 1,
              "pick": [d["group"], d["tick"]]} for e, d in chosen]
    return c.run_pool(tasks, workers, PROFILE_PATH)


# --- benchmark and calibration ---------------------------------------------------------------------


def command_benchmark(args: argparse.Namespace) -> int:
    from fractions import Fraction as F

    cases = {"no flip": cs.TwoState(F(1), F(3, 4), F(1, 4)), "expected flip": cs.TwoState(F(1), F(1, 2), F(1, 4))}
    for name, case in cases.items():
        print(f"{name:14s} D_E = {case.difference('E')}, D_B = {case.difference('B')}, turning p = {case.threshold()},"
              f" E[D | p = 1/2] = {case.expected(F(1, 2))}")
    print("noisy draws: the no-flip case with unit noise; see tests/test_conditional_stats.py")
    return 0


def command_calibrate(args: argparse.Namespace) -> int:
    out = Path(args.out)
    for condition in args.conditions:
        config = config_for(condition)
        started = time.perf_counter()
        source = source_digest()
        bases = run_baselines(condition, CALIBRATION, range(args.episodes), args.workers)
        chosen = []
        for e, base in sorted(bases.items()):
            eligible = [d for d in base["decisions"] if c.eligibility(d, config, max(WINDOWS)) is None]
            for d in random.Random(f"{CALIBRATION}/{condition}/{e}/uniform").sample(eligible, args.per_episode):
                chosen.append((e, d))
        branches = {r["key"]: r for r in run_branches(condition, CALIBRATION, chosen, max(WINDOWS), args.workers)}
        unchanged(source)
        rows = []
        for e, d in chosen:
            branch = branches[(e, d["group"], d["tick"])]
            rows.append({"episode": e, **compact(d), "features": c.features(d),
                         "D": {str(w): c.paired_difference(bases[e]["stage_costs"], branch["stage_costs"],
                                                           config.warmup_ticks, d["tick"], w) for w in WINDOWS}})
        decisions = {e: [compact(d) for d in base["decisions"]] for e, base in bases.items()}
        flow = {}
        for w in WINDOWS:
            counts = {}
            for ds in decisions.values():
                for d in ds:
                    reason = c.eligibility(d, config, w) or "eligible"
                    counts[reason] = counts.get(reason, 0) + 1
            flow[str(w)] = counts
        wall = time.perf_counter() - started
        write_json(RUNS_DIR / "calibration" / f"{condition}_decisions.json",
                   {"condition": condition, "namespace": CALIBRATION, "episodes": args.episodes,
                    "decisions": {str(e): ds for e, ds in decisions.items()}})
        write_json(out / f"{condition}.json", {
            "condition": condition, "namespace": CALIBRATION, "episodes": args.episodes, "per_episode": args.per_episode,
            "windows": list(WINDOWS), "source_sha256": source, "profile_sha256": sha256_file(PROFILE_PATH),
            "wall_s": wall, "flow": flow, "baseline_costs": {str(e): b["cost"] for e, b in sorted(bases.items())},
            "rows": rows}, records_key="rows")
        print(f"{condition}: {len(bases)} baselines and {len(rows)} branches in {wall:.0f} s")
    return 0


CANDIDATE_SPECS = {
    "group_light": {"group": True, "light": True},
    "group_light_delay300": {"group": True, "light": True, "cuts": {"smoothed_delay_us": [300]}},
    "group_light_delay700": {"group": True, "light": True, "cuts": {"smoothed_delay_us": [700]}},
    "group_delay": {"group": True, "cuts": {"smoothed_delay_us": [300, 1500]}},
    "light_delay": {"light": True, "cuts": {"smoothed_delay_us": [300, 1500]}},
    "group_light_ack": {"group": True, "light": True, "cuts": {"since_ack_us": [9000]}},
}


def summarize_sample(rows: list[dict], decisions: dict, config, spec: dict, threshold_us: int, window: int,
                     tau: float, alpha: float, min_units: int) -> dict:
    """Judge one stratification on a uniform branch sample: every sampled decision of an episode counts in
    its cell with equal weight, and the natural masses come from every eligible decision of the baselines."""
    spec = dict(spec, groups=config.groups)
    names = c.strata(spec)
    cells = [(s, q) for s in names for q in ("low", "high")]
    episodes = sorted({r["episode"] for r in rows})
    sums = {(e, cell): [0, 0.0] for e in episodes for cell in cells}
    for r in rows:
        cell = (c.stratum(r, spec), c.backlog_class(r["backlog"]["total_us"], threshold_us))
        entry = sums[(r["episode"], cell)]
        entry[0] += 1
        entry[1] += r["D"][str(window)]
    counts = {}
    for e in episodes:
        cell_counts, _ = c.cell_counts(decisions[str(e)], config, window, spec, threshold_us)
        counts[e] = {cell: len(v) for cell, v in cell_counts.items()}
    totals = [sum(counts[e].values()) for e in episodes]
    level = 1 - alpha / len(cells)
    out = {}
    for cell in cells:
        estimate = cs.ratio([tuple(sums[(e, cell)]) for e in episodes])
        mass = cs.ratio([(n, counts[e].get(cell, 0)) for e, n in zip(episodes, totals)])
        interval = estimate.interval(level)
        out[cell] = {"units": estimate.units, "mean": estimate.estimate, "low": interval and interval[0],
                     "high": interval and interval[1], "verdict": cs.verdict(estimate, tau, level, min_units),
                     "mass": mass.estimate}
    statuses = {s: cs.pair_status(out[(s, "low")]["verdict"], out[(s, "high")]["verdict"]) for s in names}
    return {"strata": len(names), "cells": {f"{'|'.join(s)}#{q}": v for (s, q), v in out.items()}, "status": {
        "|".join(s): st for s, st in statuses.items()}, "mass_by_status": {
        status: ordered_sum((out[(s, "low")]["mass"] or 0) + (out[(s, "high")]["mass"] or 0)
                    for s, st in statuses.items() if st == status) for status in (cs.CONFIRMED, cs.POSSIBLE, cs.EXCLUDED)}}


def command_calibration_summary(args: argparse.Namespace) -> int:
    summary = {"threshold_us": args.threshold_us, "window": args.window, "tau": args.tau, "alpha": args.alpha,
               "min_units": args.min_units, "delta_J": DELTA_J, "budget": BUDGET, "conditions": {}}
    window_means = {}
    for condition in args.conditions:
        config = config_for(condition)
        sample = read_json(Path(args.calibration) / f"{condition}.json")
        decisions = read_json(RUNS_DIR / "calibration" / f"{condition}_decisions.json")["decisions"]
        rows = sample["rows"]
        windows = {}
        for w in sample["windows"]:
            values = [r["D"][str(w)] for r in rows]
            mean = ordered_sum(values) / len(values)
            sd = (ordered_sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
            windows[str(w)] = {"mean": mean, "sd": sd, "negative_share": sum(v < 0 for v in values) / len(values)}
        window_means[condition] = {w: v["mean"] for w, v in windows.items()}
        eligible = [d for ds in decisions.values() for d in ds if c.eligibility(d, config, args.window) is None]
        backlog = sorted(d["backlog"]["total_us"] for d in eligible)
        delays = sorted(c.features(d)["smoothed_delay_us"] for d in eligible)
        per_episode = len(eligible) / len(decisions)
        charged = config.groups * (config.ticks - config.warmup_ticks)
        cells = 2 * len(c.strata(dict(DESIGN["spec"], groups=config.groups)))
        sd = windows[str(args.window)]["sd"]
        n = BUDGET["design_a_episodes"]
        entry = {"windows": windows, "flow": sample["flow"],
                 "backlog_quantiles": {str(p): backlog[int(p * (len(backlog) - 1))] for p in (0.25, 0.5, 0.75, 0.9, 0.99)},
                 "high_backlog_share": sum(b >= args.threshold_us for b in backlog) / len(backlog),
                 "smoothed_delay_quantiles": {str(p): delays[int(p * (len(delays) - 1))] for p in (0.1, 0.25, 0.5, 0.75, 0.9)},
                 "tau_basis": {"eligible_per_episode": per_episode, "charged_stage_costs_per_episode": charged,
                               "tau": DELTA_J * charged / per_episode},
                 "precision": {"sd_D": sd, "cells": cells, "episodes": n,
                               "half_width_full_reach": t_quantile(1 - args.alpha / (2 * cells), n - 1) * sd / math.sqrt(n)},
                 "specs": {}}
        for name, spec in CANDIDATE_SPECS.items():
            entry["specs"][name] = summarize_sample(rows, decisions, config, spec, args.threshold_us, args.window,
                                                    args.tau, args.alpha, args.min_units)
        summary["conditions"][condition] = entry
        print(condition, "windows", {w: (round(v["mean"], 3), round(v["sd"], 3)) for w, v in windows.items()},
              "high backlog share", round(entry["high_backlog_share"], 3), "tau basis",
              round(entry["tau_basis"]["tau"], 4), "median smoothed delay", entry["smoothed_delay_quantiles"]["0.5"],
              "half-width", round(entry["precision"]["half_width_full_reach"], 3))
        for name, result in entry["specs"].items():
            verdicts = {}
            for v in result["cells"].values():
                verdicts[v["verdict"]] = verdicts.get(v["verdict"], 0) + 1
            print(f"  {name:22s} strata {result['strata']:2d} verdicts {verdicts} mass {result['mass_by_status']}")
    # The window rule: the smallest window whose mean reaches 95% of the 30-tick mean in every condition.
    summary["window_rule"] = next((w for w in WINDOWS if all(means[str(w)] >= 0.95 * means[str(max(WINDOWS))]
                                                              for means in window_means.values())), max(WINDOWS))
    print("window rule picks", summary["window_rule"])
    write_json(Path(args.out), summary)
    return 0


# --- the full-history construction -----------------------------------------------------------------


def choose_redraw(tables: dict, config, window: int, namespace: str, condition: str, salt: str) -> tuple[dict, dict]:
    """One eligible decision per episode, drawn uniformly among those after a registration of the leader's own
    request (the redraw starts there); also how many eligible decisions lacked one."""
    chosen, lacking = {}, {}
    for e, table in sorted(tables.items()):
        eligible = [d for d in table if c.eligibility(d, config, window) is None]
        usable = [d for d in eligible if d["history"]["registered_us"] is not None]
        lacking[e] = len(eligible) - len(usable)
        chosen[e] = random.Random(f"{namespace}/{condition}/{e}/{salt}").choice(usable)
    return chosen, lacking


def redraw_task(config, namespace: str, condition: str, e: int, d: dict, r: int, window: int, salt: str,
                fast: bool) -> dict:
    task = {"key": (e, r, "fast" if fast else "precise"), "config": config_to_dict(config), "namespace": namespace,
            "condition": condition, "episode": e, "method": silent_method(), "stop_tick": d["tick"] + window + 1,
            "pick": [d["group"], d["tick"]],
            "redraw": {"group": d["group"], "after_us": d["history"]["registered_us"], "decision_tick": d["tick"],
                       "key": f"{salt}/{r}"}}
    if fast:
        task["forced"] = [(d["group"], d["tick"], "fast")]
    return task


def redraw_decisions(condition: str, namespace: str, chosen: dict, plan: dict, window: int, threshold_us: int,
                     spec: dict, workers: int, *, allow_failures: bool = False, stats: list | None = None) -> dict:
    """Rejection sampling of the unseen world under each chosen decision's whole history.

    Precise redraws run to the end of the window in batches until ``plan['accepted']`` of them show the
    leader exactly the original view and history and each backlog class holds ``plan['quota']``, or
    ``plan['cap']`` have been tried. The first accepted draws in draw order form the share sample, the first
    ones of each class its class sample; both selections depend on acceptance and class alone, never on D, so
    each is a sample of independent draws of the unseen world given that history (and class). Only sampled
    draws get the forced fast branch.
    """
    config = config_for(condition)
    share_n, quota, cap, batch, salt = (plan[k] for k in ("accepted", "quota", "cap", "batch", "salt"))
    target = {e: digest(identity(d)) for e, d in chosen.items()}
    tried = {e: 0 for e in chosen}
    kept = {e: {} for e in chosen}
    rejected = {e: {} for e in chosen}
    failures = {e: [] for e in chosen}

    def satisfied(e: int) -> bool:
        classes = [entry[0] for entry in kept[e].values()]
        return len(classes) >= share_n and all(classes.count(q) >= quota for q in ("low", "high"))

    while True:
        tasks = []
        for e, d in chosen.items():
            if satisfied(e) or tried[e] >= cap:
                continue
            n = min(batch, cap - tried[e])
            tasks += [redraw_task(config, namespace, condition, e, d, r, window, salt, False)
                      for r in range(tried[e], tried[e] + n)]
            tried[e] += n
        if not tasks:
            break
        for run in c.run_pool(tasks, workers, PROFILE_PATH, allow_failures=allow_failures):
            e, r, _ = run["key"]
            if stats is not None:
                stats.append({"status": run["status"], "wall_s": run["wall_s"], "peak_memory_mb": run["peak_memory_mb"]})
            if run["status"] != "ok":
                failures[e].append({"draw": r, "branch": "precise", "error": run["error"]})
                continue
            seen = run["decisions"][0]
            if not seen["skipped"] and digest(identity(seen)) == target[e]:
                kept[e][r] = (c.backlog_class(seen["backlog"]["total_us"], threshold_us), seen["backlog"],
                              run["stage_costs"])
            else:
                original = identity(chosen[e])["view"]
                reason = "skipped" if seen["skipped"] else ",".join(sorted(
                    k for k, v in identity(seen)["view"].items() if v != original.get(k))) or "history"
                rejected[e][reason] = rejected[e].get(reason, 0) + 1
    samples = {}
    for e in chosen:
        order = sorted(kept[e])
        by_class = {}
        for r in order:
            by_class.setdefault(kept[e][r][0], []).append(r)
        samples[e] = (set(order[:share_n]), {r for members in by_class.values() for r in members[:quota]})
    tasks = [redraw_task(config, namespace, condition, e, chosen[e], r, window, salt, True)
             for e in chosen for r in sorted(samples[e][0] | samples[e][1])]
    fast = {run["key"][:2]: run for run in c.run_pool(tasks, workers, PROFILE_PATH, allow_failures=allow_failures)}
    if stats is not None:
        stats += [{"status": run["status"], "wall_s": run["wall_s"], "peak_memory_mb": run["peak_memory_mb"]}
                  for run in fast.values()]
    out = {}
    for e, d in chosen.items():
        share, quota_draws = samples[e]
        draws = []
        for r in sorted(kept[e]):
            q, backlog, precise_costs = kept[e][r]
            entry = {"draw": r, "class": q, "backlog": backlog, "backlog_us": backlog["total_us"],
                     "identity": target[e], "in_share_sample": r in share, "in_class_sample": r in quota_draws}
            if r in share or r in quota_draws:
                run = fast[(e, r)]
                if run["status"] != "ok":
                    failures[e].append({"draw": r, "branch": "fast", "error": run["error"]})
                    entry["status"] = "failed"
                else:
                    seen = run["decisions"][0]
                    if seen["action"] != "fast" or digest(identity(seen)) != target[e]:
                        raise cs.IntegrityError(f"decision {e}: redraw {r} did not force the fast path from the "
                                                f"same history")
                    entry["D"] = c.paired_difference(precise_costs, run["stage_costs"], config.warmup_ticks,
                                                     d["tick"], window)
            draws.append(entry)
        out[e] = {"episode": e, "status": "ok", "group": d["group"], "tick": d["tick"], "bin": d["bin"],
                  "stratum": "|".join(c.stratum(d, spec)), "features": c.features(d), "identity": target[e],
                  "view": identity(d)["view"], "history": d["history"], "original_backlog": d["backlog"],
                  "tried": tried[e], "accepted": len(kept[e]), "rejected": rejected[e], "failures": failures[e],
                  "draws": draws}
    return out


def command_redraw(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    source = source_digest()
    config = config_for(args.condition)
    plan = dict(DESIGN["full_history"], accepted=args.accepted, quota=args.quota, cap=args.cap, batch=args.batch,
                salt=args.salt)
    bases = run_baselines(args.condition, args.namespace, range(args.first, args.first + args.decisions), args.workers)
    chosen, lacking = choose_redraw({e: b["decisions"] for e, b in bases.items()}, config, args.window,
                                    args.namespace, args.condition, args.salt)
    del bases
    result = redraw_decisions(args.condition, args.namespace, chosen, plan, args.window, args.threshold_us,
                              DESIGN["spec"], args.workers)
    unchanged(source)
    write_json(Path(args.out), {"condition": args.condition, "namespace": args.namespace, "plan": plan,
                                "window": args.window, "threshold_us": args.threshold_us, "source_sha256": source,
                                "wall_s": time.perf_counter() - started, "lacking_registration": lacking,
                                "records": [result[e] for e in sorted(result)]}, records_key="records")
    for e, v in sorted(result.items()):
        line = []
        for q in ("low", "high"):
            values = [x["D"] for x in v["draws"] if x["in_class_sample"] and x["class"] == q and "D" in x]
            if values:
                mean = sum(values) / len(values)
                se = (sum((x - mean) ** 2 for x in values) / (len(values) - 1) / len(values)) ** 0.5 if len(values) > 1 else float("nan")
                line.append(f"{q} {len(values):2d} {mean:+.2f}±{se:.2f}")
        shares = [x["class"] for x in v["draws"] if x["in_share_sample"]]
        print(f"episode {e:4d} g{v['group']} tick {v['tick']:3d} {v['bin']:22s} accepted {v['accepted']:3d}/{v['tried']:3d} "
              f"high share {shares.count('high')}/{len(shares)}  {' | '.join(line)}  rejected {v['rejected']}")
    return 0


# --- rule families and tuning ------------------------------------------------------------------------


def family_method(name: str, family: dict, fast_keys, design: dict) -> dict:
    spec = design["spec"]
    if not (spec.get("group") and spec.get("light") and set(spec.get("cuts", {})) == {"smoothed_delay_us"}):
        raise ValueError("a table rule reads group, light and the smoothed grant delay")
    policy = Policy("table", threshold=float(design["threshold_us"]) if family["split"] == "queue" else 0.0,
                    fast_keys=tuple(fast_keys), cuts_us=tuple(float(v) for v in spec["cuts"]["smoothed_delay_us"]),
                    split=family["split"])
    return Method(name, False, family["feedback"], policy, tuple(family["thresholds_us"]), 0,
                  family["oracle"]).describe()


def family_key(decision: dict, family: dict, design: dict) -> str:
    """The key a family's table reads, computed from a recorded silent-baseline decision. For the quantized
    family the symbol is approximated by the registered backlog at the decision, since the silent baseline
    broadcasts nothing; the key only ranks candidates, which are then judged in closed loop."""
    key = "|".join(c.stratum(decision, design["spec"]))
    if family["split"] == "symbol":
        key += f"|symbol:{int(decision['backlog']['registered_us'] >= design['threshold_us'])}"
    elif family["split"] == "queue":
        key += "|" + c.backlog_class(decision["backlog"]["total_us"], design["threshold_us"])
    return key


def rank_keys(rows: list[dict], family: dict, design: dict) -> list[dict]:
    """Keys ordered from the most to the least favourable to the fast path by their calibration mean D."""
    window = str(design["window"])
    groups = {}
    for row in rows:
        groups.setdefault(family_key(row, family, design), []).append(row["D"][window])
    ranked = [{"key": k, "mean_D": ordered_sum(v) / len(v), "rows": len(v)} for k, v in groups.items()]
    return sorted(ranked, key=lambda item: (item["mean_D"], item["key"]))


LEDGER_KEYS = ("data", "sensing_data", "feedback", "request", "grant", "ack", "idle")
COUNT_KEYS = ("frames", "fast", "precise", "skipped_cpu", "transactions", "missed_ticks", "declared_failures",
              "superseded", "held_sends")


def resources(runs: list[dict]) -> dict:
    """Mean ledger and counts per episode: airtime by frame kind in microseconds, processor busy time summed
    over the leaders, and event counts."""
    n = len(runs)
    out = {f"{k}_us": sum(r["ledger"][k] for r in runs) / n for k in LEDGER_KEYS}
    out["cpu_busy_us"] = sum(sum(r["ledger"]["cpu_busy"]) for r in runs) / n
    out.update({k: sum(r["counts"].get(k, 0) for r in runs) / n for k in COUNT_KEYS})
    return out


def command_tune(args: argparse.Namespace) -> int:
    design, source, started = DESIGN, source_digest(), time.perf_counter()
    episodes = list(range(design["tuning"]["episodes"]))
    document = {"design": design, "families": FAMILIES, "namespace": CALIBRATION, "episodes": episodes,
                "source_sha256": source, "conditions": {}}
    total_runs = 0
    for condition in args.conditions:
        config = config_for(condition)
        path = STUDY_DIR / "calibration" / f"{condition}.json"
        calibration = read_json(path)
        families, tasks = {}, []
        for name, family in FAMILIES.items():
            ranked = rank_keys(calibration["rows"], family, design)
            entries = []
            for k in range(design["tuning"]["candidates"]):
                keys = [item["key"] for item in ranked[:k]]
                method = family_method(f"{name}_{k}", family, keys, design)
                entries.append({"k": k, "fast_keys": keys, "method": method})
                tasks += [{"key": (name, k, e), "config": config_to_dict(config), "namespace": CALIBRATION,
                           "condition": condition, "episode": e, "method": method, "record": False}
                          for e in episodes]
            families[name] = {"ranking": ranked, "candidates": entries}
        runs = {r["key"]: r for r in c.run_pool(tasks, args.workers, PROFILE_PATH)}
        total_runs += len(tasks)
        for name, entry in families.items():
            for candidate in entry["candidates"]:
                mine = [runs[(name, candidate["k"], e)] for e in episodes]
                candidate["costs"] = [r["cost"] for r in mine]
                candidate["mean_J"] = ordered_sum(candidate["costs"]) / len(mine)
                candidate["resources"] = resources(mine)
            entry["selected"] = min(entry["candidates"], key=lambda x: (x["mean_J"], x["k"]))["k"]
        baseline = [calibration["baseline_costs"][str(e)] for e in episodes]
        empty = {name: entry["candidates"][0]["costs"] for name, entry in families.items()}
        checks = {"empty_silent_table_is_the_baseline": empty["silent"] == baseline,
                  "empty_free_table_is_the_baseline": empty["free_q"] == baseline,
                  "empty_broadcast_tables_coincide": empty["uninformative"] == empty["quantized"]}
        if not checks["empty_silent_table_is_the_baseline"]:
            raise RuntimeError("the empty silent table does not reproduce the always-precise baseline")
        document["conditions"][condition] = {"calibration_sha256": sha256_file(path), "baseline_costs": baseline,
                                             "families": families, "checks": checks}
        print(condition, "checks", checks)
        for name, entry in families.items():
            best = entry["candidates"][entry["selected"]]
            print(f"  {name:14s} selected k = {best['k']:2d} mean J {best['mean_J']:.5f} (k = 0: "
                  f"{entry['candidates'][0]['mean_J']:.5f}) keys {best['fast_keys']}")
    unchanged(source)
    document["runs"] = total_runs
    document["wall_s"] = time.perf_counter() - started
    document["workers"] = args.workers
    write_json(Path(args.out), document)
    return 0


# --- the frozen protocol -----------------------------------------------------------------------------


def build_protocol(tuning: dict, tuning_sha: str, *, workers: int, memory_limit_mb: int, namespace: str = HELDOUT,
                   budget: dict = BUDGET, first: int = 0) -> dict:
    source = source_digest()
    baseline = silent_method("slow_cpu")
    if any(silent_method(condition) != baseline for condition in CONDITIONS):
        raise ValueError("STUDY-001's silent arm differs between conditions")
    policies = {}
    for condition in CONDITIONS:
        families = tuning["conditions"][condition]["families"]
        policies[condition] = {}
        for name in FAMILIES:
            chosen = families[name]["candidates"][families[name]["selected"]]
            policies[condition][name] = {"k": chosen["k"], "fast_keys": chosen["fast_keys"], "method": chosen["method"],
                                         "tuning_mean_J": chosen["mean_J"], "diagnostic": FAMILIES[name]["diagnostic"]}
    per_run = tuning["wall_s"] * tuning["workers"] / tuning["runs"]
    distinct = {condition: len({json.dumps({k: v for k, v in p["method"].items() if k != "name"}, sort_keys=True)
                                for p in policies[condition].values()}) for condition in CONDITIONS}
    planned_runs = {condition: {"design_a_baselines": budget["design_a_episodes"],
                                "design_a_branches_about": 25 * budget["design_a_episodes"],
                                "full_history_runs_about": budget["full_history_decisions"] * (1 + 60 + 34),
                                "policy_runs_at_most": distinct[condition] * budget["policy_episodes"]}
                    for condition in CONDITIONS}
    episode_equivalents = sum(r["design_a_baselines"] + 0.5 * r["design_a_branches_about"]
                              + 0.5 * r["full_history_runs_about"] + r["policy_runs_at_most"]
                              for r in planned_runs.values())
    protocol = {
        "study": "STUDY-002", "schema_version": 1,
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "question": PROTOCOL_TEXT["question"],
        "conditions": list(CONDITIONS), "main_condition": "slow_cpu", "control_condition": "poisson",
        "configs": {condition: config_to_dict(config_for(condition)) for condition in CONDITIONS},
        "baseline": baseline, "design": DESIGN, "budget": budget, "families": FAMILIES, "policies": policies,
        "definitions": {k: v for k, v in PROTOCOL_TEXT.items() if k != "question"},
        "metric": {"name": "J", "delta_J": DELTA_J, "source": "STUDY-001 protocol metric"},
        "namespaces": {"calibration": CALIBRATION, "heldout": namespace},
        "heldout": {"namespace": namespace,
                    "design_a": {"episodes": [first, first + budget["design_a_episodes"]]},
                    "full_history": {"episodes": [first, first + budget["full_history_decisions"]]},
                    "policies": {"episodes": [first, first + budget["policy_episodes"]],
                                 "verify_episodes": budget["verify_episodes"]}},
        "inputs": {"source_sha256": source, "source_commit": git("rev-parse", "HEAD"),
                   "profile_sha256": sha256_file(PROFILE_PATH),
                   "profile_version": read_json(PROFILE_PATH)["version"],
                   "study_001_protocol_sha256": sha256_file(STUDY_001_PROTOCOL),
                   "calibration_sha256": {name: (sha256_file(STUDY_DIR / "calibration" / name)
                                                 if (STUDY_DIR / "calibration" / name).exists() else None)
                                          for name in CALIBRATION_FILES},
                   "tuning_sha256": tuning_sha},
        "resources": {"workers": workers, "memory_limit_mb": memory_limit_mb,
                      "tuning_per_run_wall_s": per_run, "planned_runs": planned_runs,
                      "heldout_wall_estimate_s": episode_equivalents * per_run / workers},
        "analysis_entry": ["python -B tools/run_study2.py heldout",
                           "python -B tools/run_study2.py analyze",
                           "python -B tools/run_study2.py tables",
                           "python -B tools/run_study2.py figures",
                           "python -B tools/run_study2.py replay"],
    }
    return protocol


def command_freeze(args: argparse.Namespace) -> int:
    tuning_path = Path(args.tuning)
    tuning = read_json(tuning_path)
    if tuning["source_sha256"] != source_digest():
        raise ValueError("the code changed since tuning; tune again before freezing")
    if tuning["design"] != DESIGN or tuning["families"] != FAMILIES:
        raise ValueError("the tuning ran another design")
    if not args.allow_uncommitted and git("status", "--porcelain", "--", "src", "tools", str(PROFILE_PATH)):
        raise ValueError("commit the code and the profile before freezing")
    missing = [name for name in CALIBRATION_FILES if not (STUDY_DIR / "calibration" / name).exists()]
    if missing:
        raise ValueError(f"the calibration evidence lacks {missing}")
    protocol = build_protocol(tuning, sha256_file(tuning_path), workers=args.workers,
                              memory_limit_mb=args.memory_limit_mb)
    write_json(PROTOCOL_PATH, protocol)
    print(f"protocol -> {PROTOCOL_PATH} sha256 {sha256_file(PROTOCOL_PATH)}; held-out estimate "
          f"{protocol['resources']['heldout_wall_estimate_s'] / 60:.0f} min at {args.workers} workers")
    return 0


def command_dry_run(args: argparse.Namespace) -> int:
    """The whole held-out pipeline on a few spare calibration episodes, outside the held-out namespace: a
    rehearsal of every stage, the analysis, the tables, the figures and a replay before anything is frozen."""
    out = Path(args.out)
    tuning = {"source_sha256": source_digest(), "design": DESIGN, "families": FAMILIES, "wall_s": 1.0,
              "workers": 1, "runs": 1, "conditions": {}}
    for condition in CONDITIONS:
        rows = read_json(STUDY_DIR / "calibration" / f"{condition}.json")["rows"]
        families = {}
        for name, family in FAMILIES.items():
            # The rehearsal gives the silent and quantized rules one fast key, so they really run, and leaves
            # the other two empty, so the equivalence check and the reuse run as well.
            keys = [item["key"] for item in rank_keys(rows, family, DESIGN)[:1]] if name in ("silent", "quantized") else []
            families[name] = {"selected": 0, "candidates": [
                {"k": 1, "fast_keys": keys, "method": family_method(f"{name}_1", family, keys, DESIGN), "mean_J": None}]}
        tuning["conditions"][condition] = {"families": families}
    budget = {"design_a_episodes": args.episodes, "full_history_decisions": args.decisions,
              "policy_episodes": args.episodes, "verify_episodes": 2}
    protocol = build_protocol(tuning, "rehearsal", workers=args.workers, memory_limit_mb=4096, namespace=CALIBRATION,
                              budget=budget, first=args.first)
    protocol["design"] = dict(protocol["design"], min_units=2,
                              full_history=dict(DESIGN["full_history"], accepted=6, quota=3, cap=12, batch=6, min_draws=3))
    write_json(out / "protocol.json", protocol)
    protocol_sha = sha256_file(out / "protocol.json")
    run_stages(protocol, protocol_sha, {"freeze_commit": None, "head_commit": None}, CONDITIONS,
               ("design-a", "full-history", "policies"), args.workers, out, out / "tables")
    results = analyze(protocol, protocol_sha, out)
    write_json(out / "results.json", results)
    (out / "tables.md").write_text(render_tables(results), encoding="utf-8", newline="\n")
    for name, figure in (("cells.svg", cells_figure), ("full_history.svg", full_history_figure),
                         ("policies.svg", policy_figure)):
        (out / name).write_text(figure(results), encoding="utf-8", newline="\n")
    replay = argparse.Namespace(protocol=str(out / "protocol.json"), heldout=str(out), condition="slow_cpu",
                                episode=None, stratum=None, backlog_class=None)
    code = command_replay(replay)
    print(f"rehearsal -> {out}; replay {'passed' if code == 0 else 'FAILED'}")
    return code


def load_protocol(require_commit: bool) -> tuple[dict, str, dict]:
    protocol = read_json(PROTOCOL_PATH)
    sha = sha256_file(PROTOCOL_PATH)
    commits = {"freeze_commit": None, "head_commit": None}
    if require_commit:
        if git("status", "--porcelain", "--", str(PROTOCOL_PATH), str(PROFILE_PATH), "src", "tools"):
            raise ValueError("commit the frozen protocol, the profile and the code before running held-out episodes")
        commits["freeze_commit"] = git("log", "-n", "1", "--format=%H", "--", str(PROTOCOL_PATH))
        if not commits["freeze_commit"]:
            raise ValueError("the protocol has never been committed")
        commits["head_commit"] = git("rev-parse", "HEAD")
    if source_digest() != protocol["inputs"]["source_sha256"]:
        raise ValueError("the code differs from the code the protocol froze")
    if sha256_file(PROFILE_PATH) != protocol["inputs"]["profile_sha256"]:
        raise ValueError("the profile differs from the one the protocol froze")
    for condition in protocol["conditions"]:
        if config_to_dict(config_for(condition)) != protocol["configs"][condition]:
            raise ValueError(f"the {condition} configuration differs from the frozen one")
    return protocol, sha, commits


# --- held-out stages ---------------------------------------------------------------------------------


def run_design_a(protocol: dict, condition: str, workers: int, tables: Path) -> tuple[list[dict], list[dict]]:
    """Recorded baselines, then one forced branch per non-empty cell and episode. Returns the episode
    records and the raw run summaries (status, wall time, memory); bulk decision tables go to ``tables``."""
    design = protocol["design"]
    namespace = protocol["heldout"]["namespace"]
    config = config_from_dict(protocol["configs"][condition])
    window, threshold = design["window"], design["threshold_us"]
    spec = dict(design["spec"], groups=config.groups)
    first, last = protocol["heldout"]["design_a"]["episodes"]
    common = {"config": protocol["configs"][condition], "namespace": namespace, "condition": condition,
              "method": protocol["baseline"]}
    records, costs, planned, branch_tasks, stats = {}, {}, {}, [], []
    for start in range(first, last, CHUNK):
        tasks = [dict(common, key=e, episode=e) for e in range(start, min(start + CHUNK, last))]
        for run in c.run_pool(tasks, workers, PROFILE_PATH, allow_failures=True):
            e = run["key"]
            stats.append({"status": run["status"], "wall_s": run["wall_s"], "peak_memory_mb": run["peak_memory_mb"]})
            if run["status"] != "ok":
                records[e] = {"episode": e, "status": "failed", "error": run["error"]}
                continue
            table_sha = write_gz(tables / condition / f"{e:04d}.json.gz", [compact(d) for d in run["decisions"]])
            cells, flow = c.cell_counts(run["decisions"], config, window, spec, threshold)
            plan = c.plan_branches(run["decisions"], config, window, spec, threshold, f"{namespace}/{condition}/{e}/design-a")
            counts = {}
            for (s, q), members in sorted(cells.items(), key=str):
                counts.setdefault("|".join(s), {})[q] = len(members)
            branches = []
            for (s, q), d in plan.items():
                branches.append({"stratum": "|".join(s), "class": q, "group": d["group"], "tick": d["tick"],
                                 "bin": d["bin"], "backlog": d["backlog"]})
                planned[(e, d["group"], d["tick"])] = digest(identity(d))
                branch_tasks.append(dict(common, key=(e, d["group"], d["tick"]), episode=e,
                                         forced=[(d["group"], d["tick"], "fast")], stop_tick=d["tick"] + window + 1,
                                         pick=[d["group"], d["tick"]]))
            costs[e] = run["stage_costs"]
            records[e] = {"episode": e, "status": "ok", "cost": run["cost"], "flow": flow, "counts": counts,
                          "branches": branches, "ledger": run["ledger"], "run_counts": run["counts"],
                          "decisions_sha256": table_sha}
        print(f"  {condition} design A baselines {min(start + CHUNK, last)}/{last}", flush=True)
    for start in range(0, len(branch_tasks), 40 * CHUNK):
        for run in c.run_pool(branch_tasks[start:start + 40 * CHUNK], workers, PROFILE_PATH, allow_failures=True):
            e, g, t = run["key"]
            stats.append({"status": run["status"], "wall_s": run["wall_s"], "peak_memory_mb": run["peak_memory_mb"]})
            branch = next(b for b in records[e]["branches"] if (b["group"], b["tick"]) == (g, t))
            if run["status"] != "ok":
                branch.update(status="failed", error=run["error"])
                continue
            seen = run["decisions"][0]
            branch.update(status="ok", forced_fast=seen["action"] == "fast" and seen["forced"],
                          same_prefix=digest(identity(seen)) == planned[(e, g, t)],
                          D=c.paired_difference(costs[e], run["stage_costs"], config.warmup_ticks, t, window))
        print(f"  {condition} design A branches {min(start + 40 * CHUNK, len(branch_tasks))}/{len(branch_tasks)}",
              flush=True)
    return [records[e] for e in sorted(records)], stats


def run_full_history(protocol: dict, condition: str, workers: int) -> tuple[list[dict], list[dict]]:
    design = protocol["design"]
    namespace = protocol["heldout"]["namespace"]
    config = config_from_dict(protocol["configs"][condition])
    first, last = protocol["heldout"]["full_history"]["episodes"]
    common = {"config": protocol["configs"][condition], "namespace": namespace, "condition": condition,
              "method": protocol["baseline"]}
    chosen, lacking, failed, stats = {}, {}, {}, []
    for start in range(first, last, CHUNK):
        tasks = [dict(common, key=e, episode=e) for e in range(start, min(start + CHUNK, last))]
        tables = {}
        for run in c.run_pool(tasks, workers, PROFILE_PATH, allow_failures=True):
            stats.append({"status": run["status"], "wall_s": run["wall_s"], "peak_memory_mb": run["peak_memory_mb"]})
            if run["status"] != "ok":
                failed[run["key"]] = run["error"]
            else:
                tables[run["key"]] = run["decisions"]
        part, missing = choose_redraw(tables, config, design["window"], namespace, condition, design["full_history"]["salt"])
        chosen.update(part)
        lacking.update(missing)
    result = redraw_decisions(condition, namespace, chosen, design["full_history"], design["window"],
                              design["threshold_us"], design["spec"], workers, allow_failures=True, stats=stats)
    records = []
    for e in range(first, last):
        if e in failed:
            records.append({"episode": e, "status": "failed", "error": failed[e]})
        else:
            records.append(dict(result[e], lacking_registration=lacking[e]))
    return records, stats


def rule_signature(method: dict) -> tuple:
    """Rules with one signature make the same decisions on the same channel: an empty table is always
    precise, whatever it would read, and two broadcasts of one length load the channel alike."""
    policy = method["policy"]
    if policy["kind"] in ("table", "history_table") and not policy["fast_keys"]:
        return ("always precise", method["feedback"] != "silent")
    return ("rule", json.dumps({k: v for k, v in method.items() if k != "name"}, sort_keys=True))


def run_policies(protocol: dict, condition: str, workers: int, heldout_dir: Path) -> tuple[list[dict], list[dict], dict]:
    """Whole held-out episodes of every selected rule, in the protocol's order. Always precise is design A's
    baseline when the design has one and runs the frozen baseline method otherwise. A rule whose signature an
    earlier rule already has is run on the verification episodes only and reused if every outcome is
    identical; the verification keeps those outcomes, so the analysis can compare them again."""
    first, last = protocol["heldout"]["policies"]["episodes"]
    verify = protocol["heldout"]["policies"]["verify_episodes"]
    episodes = list(range(first, last))
    common = {"config": protocol["configs"][condition], "namespace": protocol["heldout"]["namespace"],
              "condition": condition, "record": False}
    verification, stats = {}, []

    def summary(run: dict) -> dict:
        stats.append({"status": run["status"], "wall_s": run["wall_s"], "peak_memory_mb": run["peak_memory_mb"]})
        if run["status"] != "ok":
            return {"status": "failed", "error": run["error"]}
        return {"status": "ok", "cost": run["cost"], "ledger": run["ledger"], "counts": run["counts"]}

    if "design_a" in protocol["heldout"]:
        design_a = {r["episode"]: r for r in read_json(heldout_dir / f"{condition}_design_a.json")["records"]}
        results = {"always_precise": {e: {"status": design_a[e]["status"], "cost": design_a[e].get("cost"),
                                          "ledger": design_a[e].get("ledger"), "counts": design_a[e].get("run_counts")}
                                      for e in episodes}}
        records = [{"rule": "always_precise", "episode": e, "reused_from": "design_a"} for e in episodes]
    else:
        runs = c.run_pool([dict(common, key=e, episode=e, method=protocol["baseline"]) for e in episodes], workers,
                          PROFILE_PATH, allow_failures=True)
        results = {"always_precise": {run["key"]: summary(run) for run in runs}}
        records = [dict(results["always_precise"][e], rule="always_precise", episode=e) for e in episodes]
        print(f"  {condition} always_precise: {len(runs)} episodes run", flush=True)
    signatures = {("always precise", False): "always_precise"}
    order = protocol.get("rule_order", {}).get(condition) or list(protocol["policies"][condition])
    for name in order:
        method = protocol["policies"][condition][name]["method"]
        signature = rule_signature(method)
        source = signatures.get(signature)
        if source is not None:
            runs = c.run_pool([dict(common, key=e, episode=e, method=method) for e in episodes[:verify]], workers,
                              PROFILE_PATH, allow_failures=True)
            checks = []
            for run in runs:
                mine, theirs = summary(run), results[source][run["key"]]
                checks.append(dict(mine, episode=run["key"], same=_same_outcome(_outcome(mine), _outcome(theirs))))
            verification[name] = {"equivalent_to": source, "episodes": checks,
                                  "passed": all(check["same"] for check in checks)}
            if verification[name]["passed"]:
                results[name] = results[source]
                records += [{"rule": name, "episode": e, "reused_from": source} for e in episodes]
                print(f"  {condition} {name}: same decisions as {source}, verified on {len(checks)} episodes", flush=True)
                continue
        signatures.setdefault(signature, name)
        runs = c.run_pool([dict(common, key=e, episode=e, method=method) for e in episodes], workers, PROFILE_PATH,
                          allow_failures=True)
        results[name] = {run["key"]: summary(run) for run in runs}
        records += [dict(results[name][e], rule=name, episode=e) for e in episodes]
        print(f"  {condition} {name}: {len(runs)} episodes run", flush=True)
    return records, stats, verification


def run_stages(protocol: dict, protocol_sha: str, commits: dict, conditions, stages, workers: int,
               out: Path, tables: Path) -> None:
    source = protocol["inputs"]["source_sha256"]
    for condition in conditions:
        for stage in stages:
            run_id, started = uuid.uuid4().hex, time.perf_counter()
            head = {"study": "STUDY-002", "stage": stage, "condition": condition,
                    "namespace": protocol["heldout"]["namespace"], "protocol_sha256": protocol_sha,
                    "source_sha256": source, "run_id": run_id, **commits}
            print(f"{condition} {stage} ...", flush=True)
            if stage == "design-a":
                records, stats = run_design_a(protocol, condition, workers, tables)
            elif stage == "full-history":
                records, stats = run_full_history(protocol, condition, workers)
            else:
                check_head(read_json(out / f"{condition}_design_a.json"), protocol_sha, protocol, condition, "design-a")
                records, stats, verification = run_policies(protocol, condition, workers, out)
                head["verification"] = verification
            unchanged(source)
            head.update(wall_s=time.perf_counter() - started, workers=workers, runs=len(stats),
                        failed_runs=sum(s["status"] != "ok" for s in stats),
                        run_wall_s=sum(s["wall_s"] for s in stats),
                        peak_worker_memory_mb=max((s["peak_memory_mb"] or 0) for s in stats) if stats else None,
                        parent_peak_memory_mb=_peak_memory_mb())
            path = out / f"{condition}_{stage.replace('-', '_')}.json"
            write_json(path, dict(head, records=records), records_key="records")
            print(f"{condition} {stage}: {len(stats)} runs, {head['failed_runs']} failed, {head['wall_s']:.0f} s -> {path}",
                  flush=True)


def command_heldout(args: argparse.Namespace) -> int:
    protocol, protocol_sha, commits = load_protocol(not args.allow_uncommitted)
    if protocol["heldout"]["namespace"] != HELDOUT:
        raise ValueError("the frozen protocol must name the held-out namespace")
    run_stages(protocol, protocol_sha, commits, args.conditions, args.stages, args.workers, Path(args.out),
               RUNS_DIR / "heldout")
    return 0


# --- analysis ------------------------------------------------------------------------------------------


def check_head(document: dict, protocol_sha: str, protocol: dict, condition: str, stage: str) -> None:
    expected = {"study": "STUDY-002", "stage": stage, "condition": condition,
                "namespace": protocol["heldout"]["namespace"], "protocol_sha256": protocol_sha,
                "source_sha256": protocol["inputs"]["source_sha256"]}
    for key, value in expected.items():
        if document.get(key) != value:
            raise cs.IntegrityError(f"{condition} {stage}: the records give {key} = {document.get(key)!r}, "
                                    f"the protocol expects {value!r}")


def planned_episodes(records: list[dict], first: int, last: int, what: str) -> None:
    seen = [r["episode"] for r in records]
    if sorted(seen) != list(range(first, last)):
        missing = sorted(set(range(first, last)) - set(seen))
        extra = sorted(set(seen) - set(range(first, last)))
        repeated = sorted({e for e in seen if seen.count(e) > 1})
        raise cs.IntegrityError(f"{what}: missing episodes {missing[:5]}, unplanned {extra[:5]}, repeated {repeated[:5]}")


def interval_or_none(values: list[float]) -> dict | None:
    return mean_interval(values).as_dict() if len(values) >= 2 else None


def analyze_design_a(protocol: dict, condition: str, document: dict) -> dict:
    design = protocol["design"]
    first, last = protocol["heldout"]["design_a"]["episodes"]
    records = document["records"]
    planned_episodes(records, first, last, f"{condition} design A")
    spec = dict(design["spec"], groups=protocol["configs"][condition]["groups"])
    strata = ["|".join(s) for s in c.strata(spec)]
    classes = design["classes"]
    counts, differences, failed, flow, branches = {}, {}, [], {}, []
    for record in records:
        e = record["episode"]
        if record["status"] != "ok":
            failed.append({"episode": e, "stage": "baseline", "error": record.get("error")})
            continue
        planned = sorted((s, q) for s, by in record["counts"].items() for q, n in by.items() if n > 0)
        present = sorted((b["stratum"], b["class"]) for b in record["branches"])
        if planned != present:
            raise cs.IntegrityError(f"{condition} episode {e}: its branches {len(present)} do not match its "
                                    f"{len(planned)} non-empty cells")
        broken = [b for b in record["branches"] if b.get("status") == "ok"
                  and not (b.get("forced_fast") and b.get("same_prefix"))]
        if broken:
            raise cs.IntegrityError(f"{condition} episode {e}: a branch did not force the fast path from the "
                                    f"baseline's own history")
        lost = [b for b in record["branches"] if b.get("status") not in ("ok", "failed")]
        if lost:
            raise cs.IntegrityError(f"{condition} episode {e}: {len(lost)} branches have no outcome")
        if any(b["status"] == "failed" for b in record["branches"]):
            failed.append({"episode": e, "stage": "branch",
                           "error": next(b["error"] for b in record["branches"] if b["status"] == "failed")})
            continue
        counts[e] = {(s, q): n for s, by in record["counts"].items() for q, n in by.items()}
        for b in record["branches"]:
            differences[(e, b["stratum"], b["class"])] = b["D"]
            branches.append(dict(b, episode=e, weight=record["counts"][b["stratum"]][b["class"]]))
        for reason, n in record["flow"].items():
            flow[reason] = flow.get(reason, 0) + n
    result = cs.stratified(counts, differences, strata, classes, tau=design["tau"], alpha=design["alpha"],
                           min_units=design["min_units"])
    legal = legal_strata(design, protocol["configs"][condition]["groups"], counts, differences)
    total = sum(flow.values())
    eligible = flow.get("eligible", 0)
    # Composition of the backlog in each class, weighted by the opportunities each branch stands for.
    composition = {}
    for q in classes:
        members = [b for b in branches if b["class"] == q]
        weight = sum(b["weight"] for b in members)
        parts = ("on_air_us", "registered_us", "requests_us", "total_us")
        composition[q] = {"mass": weight / eligible if eligible else None,
                          **{p: (sum(b["weight"] * b["backlog"][p] for b in members) / weight if weight else None)
                             for p in parts}}
    verdict_of = {(s, q): cell["verdict"] for (s, q), cell in result["cells"].items()}
    # Descriptive summaries: each class pooled over the strata, the mass of each verdict, and the hidden-queue
    # contrast within strata weighted by stratum mass, with an episode bootstrap.
    class_means = {}
    for q in classes:
        estimate = cs.ratio([(sum(n for (s, qq), n in counts[e].items() if qq == q),
                              ordered_sum(n * differences[(e, s, qq)] for (s, qq), n in counts[e].items() if qq == q and n))
                             for e in sorted(counts)])
        class_means[q] = {"mean": estimate.estimate, "se": estimate.se, "interval": estimate.interval(0.95)}
    verdict_mass = {}
    for (s, q), cell in result["cells"].items():
        verdict_mass[cell["verdict"]] = verdict_mass.get(cell["verdict"], 0.0) + (cell["mass"] or 0.0)

    def within(sample: list[int]) -> float | None:
        sums = {}
        for e in sample:
            for (s, q), n in counts[e].items():
                if n:
                    entry = sums.setdefault((s, q), [0, 0.0])
                    entry[0] += n
                    entry[1] += n * differences[(e, s, q)]
        weights, total = 0.0, 0.0
        for s in strata:
            low, high = sums.get((s, classes[0])), sums.get((s, classes[1]))
            if low and high:
                weight = low[0] + high[0]
                total += weight * (high[1] / high[0] - low[1] / low[0])
                weights += weight
        return total / weights if weights else None

    units = sorted(counts)
    draw = random.Random("study002/within-stratum-bootstrap")
    boot = sorted(v for v in (within([draw.choice(units) for _ in units]) for _ in range(500)) if v is not None)
    within_contrast = {"estimate": within(units), "bootstrap": len(boot),
                       "interval": (boot[int(0.025 * (len(boot) - 1))], boot[int(0.975 * (len(boot) - 1))]) if boot else None}
    in_precise = [b for b in branches if verdict_of[(b["stratum"], b["class"])] == cs.PRECISE_BETTER]
    worst = min(branches, key=lambda b: b["D"]) if branches else None
    return {
        "planned_episodes": last - first, "complete_episodes": len(counts), "failed": failed,
        "flow": {"total": total, "counts": flow, "shares": {k: v / total for k, v in flow.items()} if total else {}},
        "level": result["level"], "tau": result["tau"], "branches": result["branches"],
        "cells": {f"{s}#{q}": v for (s, q), v in result["cells"].items()},
        "strata": result["strata"], "mass": result["mass"], "mass_interval": result["mass_interval"],
        "identifiable_range": result["identifiable_range"], "reversal_mass": result["reversal_mass"],
        "verdict_counts": {v: sum(cell["verdict"] == v for cell in result["cells"].values())
                           for v in (cs.PRECISE_BETTER, cs.FAST_BETTER, cs.ZERO, cs.UNDETERMINED, cs.EMPTY)},
        "composition": composition, "class_means": class_means, "verdict_mass": verdict_mass,
        "within_stratum_contrast": within_contrast,
        "opportunities": result["opportunities"], "support_counts": result["support_counts"],
        "single_suffixes": {"branches": len(branches), "negative": sum(b["D"] < 0 for b in branches),
                            # Two denominators: drawn branches, each counted once, and the eligible opportunities
                            # each branch stands for (its cell's count in its episode).
                            "negative_share_of_branches": (sum(b["D"] < 0 for b in branches) / len(branches)
                                                           if branches else None),
                            "negative_share_of_opportunities": (
                                sum(b["weight"] for b in branches if b["D"] < 0) / sum(b["weight"] for b in branches)
                                if branches else None),
                            "in_precise_better_cells": len(in_precise),
                            "negative_in_precise_better_cells": sum(b["D"] < 0 for b in in_precise),
                            "most_favourable_to_fast": None if worst is None else {
                                k: worst[k] for k in ("episode", "stratum", "class", "group", "tick", "bin", "D", "backlog")}},
        "legal_strata": legal,
    }


def legal_strata(design: dict, groups: int, counts: dict, differences: dict) -> dict | None:
    """The design-A estimates on the coarse strata the routing contract can read (decision 0005): the light
    level of the image is merged out by the opportunities each branch stands for, the episode staying the unit.
    None when the frozen strata do not read the light level."""
    spec = dict(design["spec"], groups=groups)
    if not spec.get("light"):
        return None
    coarse_spec = dict(spec, light=False)
    position = 1 if spec.get("group") else 0

    def coarse(cell):
        parts = cell[0].split("|")
        return ("|".join(parts[:position] + parts[position + 1:]), cell[1])

    sums = {e: {cell: n * differences[(e, *cell)] for cell, n in counts[e].items() if n > 0} for e in counts}
    merged_counts, merged_sums = cs.merge_cells(counts, sums, coarse)
    names = ["|".join(s) for s in c.strata(coarse_spec)]
    result = cs.stratified_sums(merged_counts, merged_sums, names, design["classes"], tau=design["tau"],
                                alpha=design["alpha"], min_units=design["min_units"])
    return {"spec": {k: v for k, v in coarse_spec.items() if k != "groups"}, "level": result["level"],
            "cells": {f"{s}#{q}": v for (s, q), v in result["cells"].items()}, "strata": result["strata"],
            "mass": result["mass"], "mass_interval": result["mass_interval"],
            "identifiable_range": result["identifiable_range"], "support_counts": result["support_counts"],
            "verdict_counts": {v: sum(cell["verdict"] == v for cell in result["cells"].values())
                               for v in (cs.PRECISE_BETTER, cs.FAST_BETTER, cs.ZERO, cs.UNDETERMINED, cs.EMPTY)}}


def _is_int(value) -> bool:
    return type(value) is int


def _is_finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def check_redraws(record: dict, plan: dict, threshold_us: int, what: str) -> None:
    """One decision's redraw records must be what the frozen procedure produces, or the analysis stops.

    Draw numbers are distinct integers below the number tried; accepted, rejected and failed precise draws
    add up to it; the batches stop at the first batch after which the accepted draws satisfy the quotas, or
    at the cap. The record's identity is the digest of its own view and history and every kept draw shows
    it. Each draw's class is the frozen class of its backlog, whose parts add up. The share sample is the
    first accepted draws by number, each class sample the first draws of its class, and every sampled draw
    has a finite paired difference unless its fast branch is a recorded failure."""
    draws, tried = record["draws"], record["tried"]
    numbers = [d["draw"] for d in draws]
    if not all(_is_int(n) for n in numbers) or len(set(numbers)) != len(numbers):
        raise cs.IntegrityError(f"{what}: kept draws repeat a draw number or lack one")
    if not (_is_int(tried) and 0 < tried <= plan["cap"]) or any(not 0 <= n < tried for n in numbers):
        raise cs.IntegrityError(f"{what}: draws lie outside the {tried!r} tried, cap {plan['cap']}")
    failures = record["failures"]
    precise_failed = [f["draw"] for f in failures if f.get("branch") == "precise"]
    fast_failed = [f["draw"] for f in failures if f.get("branch") == "fast"]
    if len(precise_failed) + len(fast_failed) != len(failures) or len(set(precise_failed)) != len(precise_failed) \
            or set(precise_failed) & set(numbers) or not set(fast_failed) <= set(numbers) \
            or any(not (_is_int(n) and 0 <= n < tried) for n in precise_failed):
        raise cs.IntegrityError(f"{what}: failed draws are not distinct draws of their branch")
    rejected = record["rejected"]
    if not all(_is_int(v) and v > 0 for v in rejected.values()) or record["accepted"] != len(draws) \
            or tried != len(draws) + sum(rejected.values()) + len(precise_failed):
        raise cs.IntegrityError(f"{what}: {len(draws)} kept, {sum(rejected.values())} rejected and "
                                f"{len(precise_failed)} failed draws do not make the {tried} tried")
    if digest({"view": record["view"], "history": record["history"]}) != record["identity"] \
            or any(d["identity"] != record["identity"] for d in draws):
        raise cs.IntegrityError(f"{what}: a kept redraw shows the leader another history")
    for d in draws:
        backlog = d["backlog"]
        parts = [backlog.get(k) for k in ("on_air_us", "registered_us", "requests_us", "total_us")]
        if not all(_is_int(v) for v in parts) or parts[3] != sum(parts[:3]) or d["backlog_us"] != parts[3] \
                or d["class"] != c.backlog_class(parts[3], threshold_us):
            raise cs.IntegrityError(f"{what}: draw {d['draw']} has a backlog or class the frozen rule does not give")
    ordered = sorted(draws, key=lambda d: d["draw"])

    def satisfied(upto: int) -> bool:
        classes = [d["class"] for d in ordered if d["draw"] < upto]
        return len(classes) >= plan["accepted"] and all(classes.count(q) >= plan["quota"] for q in ("low", "high"))

    expected, done = None, 0
    while expected is None:
        done = min(done + plan["batch"], plan["cap"])
        if satisfied(done) or done == plan["cap"]:
            expected = done
    if tried != expected:
        raise cs.IntegrityError(f"{what}: {tried} draws were tried where the frozen batches stop at {expected}")
    share = {d["draw"] for d in ordered[:plan["accepted"]]}
    by_class = {}
    for d in ordered:
        by_class.setdefault(d["class"], []).append(d["draw"])
    quota = {n for members in by_class.values() for n in members[:plan["quota"]]}
    if {d["draw"] for d in draws if d["in_share_sample"] is True} != share \
            or {d["draw"] for d in draws if d["in_class_sample"] is True} != quota:
        raise cs.IntegrityError(f"{what}: the share or class sample is not the first accepted draws by number")
    for d in draws:
        sampled = d["draw"] in share or d["draw"] in quota
        if sampled and d["draw"] not in fast_failed and not _is_finite(d.get("D")):
            raise cs.IntegrityError(f"{what}: sampled draw {d['draw']} has no finite paired difference")
        if not sampled and "D" in d:
            raise cs.IntegrityError(f"{what}: draw {d['draw']} has a paired difference outside the samples")
        if (d.get("status") == "failed") != (d["draw"] in fast_failed):
            raise cs.IntegrityError(f"{what}: draw {d['draw']} and the failure list disagree")


def analyze_full_history(protocol: dict, condition: str, document: dict, design_a: dict | None = None) -> dict:
    """The fixed-prefix redraw: per natural decision, the means of D in each backlog class over redraws of the
    unseen world that keep the leader's view and history and a fixed extra world state (the past hidden
    state, the zone maps, the other groups' earlier frames and every disturbance up to the decision). Its
    statuses are detections of the frozen procedure, not the natural rate at which the hidden queue overturns
    the expected ranking given the legal history alone. ``design_a`` supplies each episode's eligible
    opportunities, for shares that weigh decisions by the opportunities they stand for."""
    design = protocol["design"]
    plan = design["full_history"]
    first, last = protocol["heldout"]["full_history"]["episodes"]
    records = document["records"]
    planned_episodes(records, first, last, f"{condition} full history")
    decisions, failed, by_episode = {}, [], {}
    for record in records:
        e = record["episode"]
        if record["status"] != "ok":
            failed.append({"episode": e, "stage": "baseline", "error": record.get("error")})
            continue
        check_redraws(record, plan, design["threshold_us"], f"{condition} decision {e}")
        sampled = [d for d in record["draws"] if d["in_share_sample"] or d["in_class_sample"]]
        if record["failures"] or any(d.get("status") == "failed" for d in sampled):
            failed.append({"episode": e, "stage": "redraw", "error": record["failures"][:1]})
            continue
        decisions[e] = [{"decision": e, "draw": d["draw"], "identity": d["identity"], "backlog_us": d["backlog_us"],
                         "D": d["D"], "in_share_sample": d["in_share_sample"],
                         "in_class_sample": d["in_class_sample"]} for d in sampled]
        by_episode[e] = record
    threshold = design["threshold_us"]
    result = cs.full_history(decisions, design["classes"], lambda b: c.backlog_class(b, threshold), tau=design["tau"],
                             alpha=design["alpha"], min_draws=plan["min_draws"])
    rows = result.pop("rows")
    tried = [r["tried"] for r in by_episode.values()]
    accepted = [r["accepted"] for r in by_episode.values()]
    high_reached = sum(rows[e]["cells"]["high"]["draws"] >= plan["min_draws"] for e in rows)
    example = None
    if result["most_likely_overturn"] is not None:
        e = result["most_likely_overturn"]
        record = by_episode[e]
        firsts = {}
        for d in record["draws"]:
            if d["in_class_sample"] and d["class"] not in firsts:
                firsts[d["class"]] = {k: d[k] for k in ("draw", "backlog", "D")}
        example = {"episode": e, "group": record["group"], "tick": record["tick"], "bin": record["bin"],
                   "stratum": record["stratum"], "view": record["view"], "history": record["history"],
                   "row": rows[e], "first_draw_of_each_class": firsts}
    fast_rows = [e for e in rows if rows[e]["overall"]["verdict"] == cs.FAST_BETTER]
    strongest = min(fast_rows, key=lambda e: rows[e]["overall"]["mean"]) if fast_rows else None
    # Denominators. Each decision is one opportunity drawn uniformly from its episode's eligible opportunities
    # after a registration of the leader's own request, so shares over decisions weigh episodes equally. The
    # share of all such opportunities weighs each decision by its episode's count of them, with the episode
    # as the unit.
    min_draws = plan["min_draws"]
    support = {"both_classes_with_min_draws": sum(all(rows[e]["cells"][q]["draws"] >= min_draws
                                                      for q in design["classes"]) for e in rows),
               "both_classes_with_two_draws": sum(all(rows[e]["cells"][q]["draws"] >= 2 for q in design["classes"])
                                                  for e in rows),
               "decisions": len(rows)}
    weighted = None
    if design_a is not None:
        eligible = {r["episode"]: r["flow"].get("eligible", 0) for r in design_a["records"] if r["status"] == "ok"}
        if all(e in eligible for e in rows):
            weights = {e: eligible[e] - by_episode[e].get("lacking_registration", 0) for e in rows}
            weighted = {"opportunities": sum(weights.values()), "share": {}, "share_interval": {}}
            for status in (cs.CONFIRMED, cs.POSSIBLE, cs.EXCLUDED):
                estimate = cs.ratio([(weights[e], weights[e] * (rows[e]["status"] == status)) for e in sorted(rows)])
                weighted["share"][status] = estimate.estimate
                weighted["share_interval"][status] = estimate.interval(0.95)
    return dict(result, planned=last - first, complete=len(decisions), failed=failed,
                procedure="fixed-prefix redraw: detections of the frozen procedure under a fixed extra world state, "
                          "not the natural rate of overturned expected rankings given the legal history",
                support=support, opportunity_weighted=weighted,
                acceptance={"tried": sum(tried), "accepted": sum(accepted),
                            "rate": sum(accepted) / sum(tried) if sum(tried) else None,
                            "decisions_below_share_sample": sum(a < plan["accepted"] for a in accepted),
                            "decisions_with_high_class_sample": high_reached,
                            "lacking_registration": sum(r.get("lacking_registration", 0) for r in by_episode.values())},
                example=example,
                strongest_fast_history=None if strongest is None else {
                    "episode": strongest, "bin": by_episode[strongest]["bin"],
                    "stratum": by_episode[strongest]["stratum"], "overall": rows[strongest]["overall"]},
                rows={str(e): dict(rows[e], bin=by_episode[e]["bin"], stratum=by_episode[e]["stratum"])
                      for e in sorted(rows)})


POLICY_CONTRASTS = (
    ("silent", "always_precise", "free legal-history rule vs always precise"),
    ("uninformative", "always_precise", "uninformative broadcast vs always precise"),
    ("quantized", "always_precise", "quantized feedback vs always precise"),
    ("quantized", "silent", "net gain of paid feedback over the free legal-history rule"),
    ("quantized", "uninformative", "content gain at equal airtime"),
    ("uninformative", "silent", "what the broadcast costs, each with its own selected table"),
    ("free_q", "silent", "diagnostic: the free true-backlog class over the legal-history rule"),
)


def policy_verdict(interval: dict, delta: float) -> str:
    if -delta < interval["low"] and interval["high"] < delta:
        return "practically equivalent"
    if interval["low"] > 0:
        return "gain"
    if interval["high"] < 0:
        return "loss"
    return "inconclusive"


BASELINE_SIGNATURE = ("always precise", False)
OUTCOME_KEYS = ("status", "cost", "ledger", "counts")


def _outcome(record: dict) -> dict:
    return {k: record.get(k) for k in OUTCOME_KEYS}


def _same_outcome(mine: dict, theirs: dict) -> bool:
    return mine["status"] == "ok" and theirs["status"] == "ok" and all(mine[k] == theirs[k] for k in OUTCOME_KEYS)


def resolve_policy_runs(protocol: dict, condition: str, document: dict, design_a: dict | None,
                        audit: dict | None = None) -> tuple[list[str], dict, dict]:
    """Every planned (rule, episode) outcome of a policy stage, with every reuse checked; or the analysis stops.

    Rules run in the frozen order of the protocol, after always precise. A rule's records are all its own
    runs or all reused from one source. Only always precise may come from design A's baselines, and only when
    design A is part of the design. Any other source must be an earlier rule with runs of its own, so reuse
    never chains or loops; both must make the same decisions on the same channel by their frozen methods
    (one rule signature); and the rule's verification must hold its own outcomes on exactly the frozen
    verification episodes, each equal to the source's. Outcomes missing from the records may come from an
    audit that reran those episodes with the frozen code; a verification without outcomes fails."""
    first, last = protocol["heldout"]["policies"]["episodes"]
    episodes = list(range(first, last))
    verify_episodes = episodes[:protocol["heldout"]["policies"]["verify_episodes"]]
    order = ["always_precise", *(protocol.get("rule_order", {}).get(condition) or protocol["policies"][condition])]
    entries = {}
    for record in document["records"]:
        key = (record["rule"], record["episode"])
        if key in entries:
            raise cs.IntegrityError(f"{condition} policies: {key} is repeated")
        if record["rule"] not in order or record["episode"] not in episodes:
            raise cs.IntegrityError(f"{condition} policies: {key} is not planned")
        entries[key] = record
    missing = [(rule, e) for rule in order for e in episodes if (rule, e) not in entries]
    if missing:
        raise cs.IntegrityError(f"{condition} policies: {len(missing)} planned runs are missing, first {missing[:3]}")
    verification = document.get("verification") or {}
    audited = (audit or {}).get("rules", {})

    def signature(rule: str) -> tuple:
        return BASELINE_SIGNATURE if rule == "always_precise" else rule_signature(protocol["policies"][condition][rule]["method"])

    table, sources = {}, {}
    for index, rule in enumerate(order):
        mine = {entries[(rule, e)].get("reused_from") for e in episodes}
        if len(mine) != 1:
            raise cs.IntegrityError(f"{condition} policies: {rule} mixes its own runs with reused ones ({sorted(map(str, mine))})")
        source = mine.pop()
        sources[rule] = source
        if source is None:
            for e in episodes:
                outcome = _outcome(entries[(rule, e)])
                if outcome["status"] not in ("ok", "failed") or (outcome["status"] == "ok" and not (
                        _is_finite(outcome["cost"]) and isinstance(outcome["ledger"], dict)
                        and isinstance(outcome["counts"], dict))):
                    raise cs.IntegrityError(f"{condition} policies: {rule} episode {e} has no complete outcome")
                table.setdefault(rule, {})[e] = outcome
            continue
        if source == "design_a":
            if rule != "always_precise" or design_a is None:
                raise cs.IntegrityError(f"{condition} policies: only always precise may reuse design A's baselines")
            base = {r["episode"]: r for r in design_a["records"]}
            table[rule] = {e: {"status": base[e]["status"], "cost": base[e].get("cost"), "ledger": base[e].get("ledger"),
                               "counts": base[e].get("run_counts")} for e in episodes}
            continue
        if source not in order[:index] or sources.get(source) not in (None, "design_a"):
            raise cs.IntegrityError(f"{condition} policies: {rule} reuses {source!r}, not an earlier rule with "
                                    f"runs of its own")
        if signature(rule) != signature(source):
            raise cs.IntegrityError(f"{condition} policies: {rule} and {source} do not make the same decisions on "
                                    f"the same channel by their frozen methods")
        check = verification.get(rule) or {}
        if check.get("equivalent_to") != source:
            raise cs.IntegrityError(f"{condition} policies: {rule} reuses {source} without a verification")
        runs = check.get("episodes") or []
        if [r.get("episode") for r in runs] != verify_episodes:
            raise cs.IntegrityError(f"{condition} policies: {rule}'s verification does not cover the frozen "
                                    f"episodes {verify_episodes}")
        if not all(r.get("status") for r in runs):
            # Outcomes the stage did not keep, from a rerun of the frozen code on the same episodes.
            rerun = audited.get(rule) or {}
            runs = rerun.get("episodes") or []
            if rerun.get("equivalent_to") != source or [r.get("episode") for r in runs] != verify_episodes:
                raise cs.IntegrityError(f"{condition} policies: {rule}'s verification keeps no outcomes and no "
                                        f"audit supplies them")
        failed = [r["episode"] for r in runs if not _same_outcome(_outcome(r), table[source][r["episode"]])]
        if failed:
            raise cs.IntegrityError(f"{condition} policies: {rule} differs from {source} on verification "
                                    f"episodes {failed}")
        table[rule] = table[source]
    return order, table, sources


def analyze_policies(protocol: dict, condition: str, document: dict, design_a: dict | None,
                     audit: dict | None = None) -> dict:
    first, last = protocol["heldout"]["policies"]["episodes"]
    episodes = list(range(first, last))
    rules, table, sources = resolve_policy_runs(protocol, condition, document, design_a, audit)
    verification = document.get("verification", {})
    complete = [e for e in episodes if all(table[rule][e]["status"] == "ok" for rule in rules)]
    failed = [{"episode": e, "rules": [rule for rule in rules if table[rule][e]["status"] != "ok"]}
              for e in episodes if e not in complete]
    out_rules = {}
    for rule in rules:
        runs = [table[rule][e] for e in complete]
        costs = [r["cost"] for r in runs]
        entry = protocol["policies"][condition].get(rule, {})
        policy = (entry.get("method") or {}).get("policy") or {}
        out_rules[rule] = {"episodes": len(runs), "mean_J": ordered_sum(costs) / len(costs) if costs else None,
                           "J_interval": interval_or_none(costs), "resources": resources(runs) if runs else None,
                           "reused_from": sources[rule], "diagnostic": entry.get("diagnostic", False),
                           "fast_keys": entry.get("fast_keys", []),
                           "reads_light": policy.get("kind") == "table",
                           "information": "augmented" if policy.get("kind") == "table" else "routing contract"}
    contrasts = {}
    for rule, reference, meaning in policy_contrasts(protocol, condition):
        if rule not in table or reference not in table:
            continue
        gains = [table[reference][e]["cost"] - table[rule][e]["cost"] for e in complete]
        interval = interval_or_none(gains)
        contrasts[f"{rule}-vs-{reference}"] = {
            "rule": rule, "reference": reference, "meaning": meaning, "interval": interval,
            "identical": all(g == 0 for g in gains),
            "verdict": None if interval is None else policy_verdict(interval, DELTA_J)}
    return {"planned_episodes": len(episodes), "complete_episodes": len(complete), "failed": failed,
            "rules": out_rules, "contrasts": contrasts, "verification": verification}


def policy_contrasts(protocol: dict, condition: str) -> tuple:
    """The frozen contrasts, or a protocol's own list."""
    return tuple(tuple(x) for x in protocol.get("contrasts", POLICY_CONTRASTS))


def analyze(protocol: dict, protocol_sha: str, heldout_dir: Path = HELDOUT_DIR, audit_dir: Path | None = None) -> dict:
    """Every estimate of the frozen design from its committed records. ``audit_dir`` holds the frozen-code
    reruns of the policy verification episodes, whose outcomes the policy stage did not keep."""
    results = {"study": "STUDY-002", "protocol_sha256": protocol_sha,
               "source_sha256": protocol["inputs"]["source_sha256"], "delta_J": DELTA_J,
               "design": protocol["design"], "conditions": {}}
    for condition in protocol["conditions"]:
        documents = {}
        for stage in ("design-a", "full-history", "policies"):
            documents[stage] = read_json(heldout_dir / f"{condition}_{stage.replace('-', '_')}.json")
            check_head(documents[stage], protocol_sha, protocol, condition, stage)
        audit = None
        if audit_dir is not None and (Path(audit_dir) / f"{condition}_policy_verification.json").exists():
            audit = read_json(Path(audit_dir) / f"{condition}_policy_verification.json")
            if (audit.get("protocol_sha256"), audit.get("source_sha256"), audit.get("condition")) != (
                    protocol_sha, protocol["inputs"]["source_sha256"], condition):
                raise cs.IntegrityError(f"{condition}: the verification audit names another protocol, code or condition")
        design_a = analyze_design_a(protocol, condition, documents["design-a"])
        full = analyze_full_history(protocol, condition, documents["full-history"], documents["design-a"])
        policies = analyze_policies(protocol, condition, documents["policies"], documents["design-a"], audit)
        incomplete = design_a["failed"] or full["failed"] or policies["failed"]
        runs = {stage: {k: documents[stage].get(k) for k in ("run_id", "freeze_commit", "head_commit", "wall_s",
                                                              "workers", "runs", "failed_runs", "run_wall_s",
                                                              "peak_worker_memory_mb", "parent_peak_memory_mb")}
                for stage in documents}
        results["conditions"][condition] = {"status": "incomplete" if incomplete else "complete",
                                            "design_a": design_a, "full_history": full, "policies": policies,
                                            "runs": runs}
    return results


def _fmt(value, spec: str = "+.5f") -> str:
    return "—" if value is None else format(value, spec)


def print_summary(results: dict) -> None:
    for condition, entry in results["conditions"].items():
        a, f, p = entry.get("design_a"), entry.get("full_history"), entry.get("policies")
        print(f"{condition} ({entry['status']})")
        if a:
            print(f"  design A: {a['complete_episodes']} of {a['planned_episodes']} episodes, {a['branches']} branches; "
                  f"verdicts {a['verdict_counts']}; identifiable range {a['identifiable_range']}")
        if f:
            print(f"  fixed-prefix redraw: {f['complete']} of {f['planned']} decisions, detections {f['counts']}, "
                  f"overall {f['overall_counts']}, acceptance {_fmt(f['acceptance']['rate'], '.3f')}")
        if p:
            for name, contrast in p["contrasts"].items():
                i = contrast["interval"] or {}
                print(f"  {name:40s} {_fmt(i.get('mean'))} [{_fmt(i.get('low'))}, {_fmt(i.get('high'))}] "
                      f"{contrast['verdict']}" + (" (identical)" if contrast["identical"] else ""))


def command_analyze(args: argparse.Namespace) -> int:
    protocol = read_json(Path(args.protocol))
    results = analyze(protocol, sha256_file(Path(args.protocol)), Path(args.heldout),
                      Path(args.audit) if args.audit else None)
    write_json(Path(args.out), results)
    print_summary(results)
    print(f"results -> {args.out}")
    return 0


# --- tables, figures and a replay ----------------------------------------------------------------------


VERDICT_ZH = {cs.PRECISE_BETTER: "精确更优", cs.FAST_BETTER: "快速更优", cs.ZERO: "实际为零",
              cs.UNDETERMINED: "不可判定", cs.EMPTY: "单位不足"}
STATUS_ZH = {cs.CONFIRMED: "确认反转", cs.POSSIBLE: "可能反转", cs.EXCLUDED: "排除反转"}
POLICY_ZH = {"practically equivalent": "实际等价", "gain": "收益", "loss": "损失", "inconclusive": "不确定"}


def _num(value, digits: int = 2, signed: bool = True) -> str:
    if value is None:
        return "—"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _range(pair, digits: int = 3) -> str:
    return "—" if pair is None else f"[{pair[0]:.{digits}f}, {pair[1]:.{digits}f}]"


def render_tables(results: dict) -> str:
    lines = ["# STUDY-002 冻结设计的结果表", "",
             f"由 `python -B tools/run_study2.py analyze` 与 `tables` 从提交的回合记录重建。协议 SHA-256 "
             f"`{results['protocol_sha256']}`，冻结源码摘要 `{results['source_sha256']}`。D 为窗口代价差 "
             f"J(快速) − J(精确)，单位为 3 组 × 10 拍阶段代价之和；τ = {results['design']['tau']}。", ""]
    for condition, entry in results["conditions"].items():
        a, f, p = entry["design_a"], entry["full_history"], entry["policies"]
        lines += [f"## {condition}（{'完整' if entry['status'] == 'complete' else '不完整'}）", ""]
        lines += design_a_lines(a) + [""] + redraw_lines(f, results["design"]["full_history"]["min_draws"])
        lines += [""] + policy_lines(p) + [""]
    return "\n".join(lines)


def design_a_lines(a: dict) -> list[str]:
    total = a["flow"]["total"]
    lines = ["### 样本流", "", "| 去向 | 机会数 | 份额 |", "|---|---:|---:|"]
    for reason in ("warmup", "dark", "cpu_skip", "end", "eligible"):
        n = a["flow"]["counts"].get(reason, 0)
        lines.append(f"| {reason} | {n} | {_num(n / total if total else None, 4, False)} |")
    lines += ["", f"计划回合 {a['planned_episodes']}，完整 {a['complete_episodes']}，失败 {len(a['failed'])}；"
                  f"分支 {a['branches']} 条，代表 {a.get('opportunities', '—')} 个合格机会。", ""]
    lines += strata_lines(a, "### 增广信息层：组 × 细光照档 × 平滑许可时延（细光照档不属于选路信息契约，裁决 0005）")
    legal = a.get("legal_strata")
    if legal:
        lines += [""] + strata_lines(legal, "### 合法粗层：组 × 平滑许可时延（细光照层按实际抽样权重合并，回合为单位）")
    s = a["single_suffixes"]
    lines += ["", f"单条后缀：{s['branches']} 条中 {s['negative']} 条 D < 0，按分支计 "
                  f"{_num(s.get('negative_share_of_branches'), 4, False)}，按每条代表的合格机会数加权 "
                  f"{_num(s.get('negative_share_of_opportunities'), 4, False)}；在精确更优格的 "
                  f"{s['in_precise_better_cells']} 条中仍有 {s['negative_in_precise_better_cells']} 条 D < 0。", "",
              "### 积压构成（按机会加权，µs）", "", "| 类 | 质量 | 在空 | 已登记 | 未登记请求 | 合计 |",
              "|---|---:|---:|---:|---:|---:|"]
    for q, comp in a["composition"].items():
        lines.append(f"| {q} | {_num(comp['mass'], 4, False)} | {_num(comp['on_air_us'], 0, False)} | "
                     f"{_num(comp['registered_us'], 0, False)} | {_num(comp['requests_us'], 0, False)} | "
                     f"{_num(comp['total_us'], 0, False)} |")
    return lines


def strata_lines(a: dict, title: str) -> list[str]:
    """A stratum table, its masses by status and its identifiable range; empty and thin cells show their
    denominators and dashes instead of failing."""
    lines = [title, "", f"每格区间为 Bonferroni 水平 {_num(a['level'], 5, False)} 的 t 区间；“回合”为到达该格的回合数"
                        f"（分母），支持：ok 至少 10 个回合，low 不足，empty 无。", "",
             "| 层 S | 自然质量 | 高 Q 份额 | 低 Q：E[D] [区间] | 判定 | 回合 | 高 Q：E[D] [区间] | 判定 | 回合 | 状态 |",
             "|---|---:|---:|---|---|---:|---|---|---:|---|"]

    def cell(x):
        text = f"{_num(x['mean'])} [{_num(x['low'])}, {_num(x['high'])}]" if x["low"] is not None else _num(x["mean"])
        return text + ("" if x.get("support", "ok") == "ok" else f"（{x['support']}）")

    for s, stratum in a["strata"].items():
        low, high = a["cells"][f"{s}#low"], a["cells"][f"{s}#high"]
        lines.append(f"| {_short(s)} | {_num(stratum['mass'], 4, False)} | {_num(stratum['class_share']['high'], 3, False)} | "
                     f"{cell(low)} | {VERDICT_ZH[low['verdict']]} | {low['units']} | {cell(high)} | "
                     f"{VERDICT_ZH[high['verdict']]} | {high['units']} | {STATUS_ZH[stratum['status']]} |")
    lines += ["", "| 状态 | 自然质量 | 95% 区间 |", "|---|---:|---|"]
    for status in (cs.CONFIRMED, cs.POSSIBLE, cs.EXCLUDED):
        lines.append(f"| {STATUS_ZH[status]} | {_num(a['mass'][status], 4, False)} | {_range(a['mass_interval'][status], 4)} |")
    lines += ["", f"被隐藏队列反转的自然质量的可识别范围：{_range(a['identifiable_range'], 4)}。"]
    return lines


def redraw_lines(f: dict, min_draws: int) -> list[str]:
    """The fixed-prefix redraw: detections of the frozen procedure, with their denominators."""
    acc, support = f["acceptance"], f.get("support") or {}
    lines = ["### 固定前缀重抽（检出程序）", "",
             "每个自然决策固定引导者的视图与历史，并固定额外世界状态 Z（决定前的隐藏状态、区域地图、其他组更早的帧与决定前的"
             "扰动），只重抽其后的世界。下列份额是冻结检出程序的结果，按决策等权；它们不是仅给定合法历史 H 时隐藏队列翻转"
             "期望排序的自然比率，后者未被识别。", "",
             f"{f['planned']} 个自然决策，完整 {f['complete']}，失败 {len(f['failed'])}；重抽 {acc['tried']} 次，"
             f"接受 {acc['accepted']}（{_num(acc['rate'], 3, False)}）；两类都达到 {min_draws} 次抽样的决策 "
             f"{support.get('both_classes_with_min_draws', '—')} 个，两类都至少 2 次的 "
             f"{support.get('both_classes_with_two_draws', '—')} 个。", "",
             "| 检出结论 | 决策数 | 份额（决策等权） | 95% 精确区间 | 份额（按合格机会加权） | 95% 区间 |",
             "|---|---:|---:|---|---:|---|"]
    weighted = f.get("opportunity_weighted") or {}
    for status in (cs.CONFIRMED, cs.POSSIBLE, cs.EXCLUDED):
        lines.append(f"| {STATUS_ZH[status]} | {f['counts'][status]} | {_num(f['share'][status], 3, False)} | "
                     f"{_range(f['share_interval'][status])} | {_num((weighted.get('share') or {}).get(status), 3, False)} | "
                     f"{_range((weighted.get('share_interval') or {}).get(status))} |")
    lines += ["", "| 固定前缀下整体 E[D] 判定 | 决策数 | 95% 精确区间 |", "|---|---:|---|"]
    for v, n in f["overall_counts"].items():
        lines.append(f"| {VERDICT_ZH[v]} | {n} | {_range(f['overall_share_interval'][v])} |")
    contrast = f["contrast"]
    lines += ["", f"同一固定前缀内高 Q 减低 Q 的平均差：{_num(contrast['mean'], 3)} {_range(contrast['interval'])}，"
                  f"只针对两类都至少有 2 次抽样的 {contrast['decisions']} 个决策。"]
    return lines


def policy_lines(p: dict) -> list[str]:
    lines = ["### 策略整回合对照（按场景配对，收益 = J(参照) − J(规则)，正值有利于规则）", "",
             f"计划回合 {p['planned_episodes']}，完整 {p['complete_episodes']}，失败 {len(p['failed'])}。", "",
             "| 规则 | 信息 | 回合 | 平均 J | 快速表键数 | 复用 | 广播 µs/回合 | 数据 µs/回合 | 快速/精确 | CPU 跳帧 |",
             "|---|---|---:|---:|---:|---|---:|---:|---|---:|"]
    information = {"augmented": "增广（读细光照）", "routing contract": "选路契约"}
    for rule, r in p["rules"].items():
        res = r["resources"] or {}
        lines.append(f"| {rule}{'（诊断）' if r['diagnostic'] else ''} | {information.get(r.get('information'), '—') if rule != 'always_precise' else '—'} | "
                     f"{r['episodes']} | {_num(r['mean_J'], 5, False)} | {len(r['fast_keys'])} | {r['reused_from'] or '—'} | "
                     f"{_num(res.get('feedback_us'), 0, False)} | {_num(res.get('data_us'), 0, False)} | "
                     f"{_num(res.get('fast'), 1, False)}/{_num(res.get('precise'), 1, False)} | {_num(res.get('skipped_cpu'), 2, False)} |")
    lines += ["", "| 对照 | 含义 | 平均收益 [95% 区间] | 判定 |", "|---|---|---|---|"]
    for name, contrast in p["contrasts"].items():
        i = contrast["interval"]
        text = "—" if i is None else f"{_num(i['mean'], 5)} [{_num(i['low'], 5)}, {_num(i['high'], 5)}]"
        verdict = "—" if contrast["verdict"] is None else POLICY_ZH[contrast["verdict"]]
        lines.append(f"| {name} | {contrast['meaning']} | {text}{'（逐回合相同）' if contrast['identical'] else ''} | {verdict} |")
    return lines


def command_tables(args: argparse.Namespace) -> int:
    results = read_json(Path(args.results))
    Path(args.out).write_text(render_tables(results), encoding="utf-8", newline="\n")
    print(f"tables -> {args.out}")
    return 0


def _short(stratum: str) -> str:
    """A stratum key for tables and figures without bars: its group, light level and smoothed delay class."""
    out = []
    for part in stratum.split("|"):
        if part.startswith("smoothed_delay_us:"):
            out.append("d≥700" if part.endswith(":1") else "d<700")
        else:
            out.append(part)
    return " ".join(out)


def cells_figure(results: dict) -> str:
    panels = []
    for condition, entry in results["conditions"].items():
        a = entry["design_a"]
        for q, series in (("low", 0), ("high", 1)):
            rows = []
            for s in a["strata"]:
                cell = a["cells"][f"{s}#{q}"]
                if cell["low"] is None or cell["verdict"] == cs.EMPTY:
                    continue
                rows.append({"label": _short(s), "mean": cell["mean"], "low": cell["low"], "high": cell["high"],
                             "series": series, "tip": f"{condition} {s} {q}: {cell['mean']:+.3f} "
                                                      f"[{cell['low']:+.3f}, {cell['high']:+.3f}], "
                                                      f"{cell['units']} episodes, {cell['verdict']}"})
            panels.append({"title": f"{condition}, {q} backlog", "rows": rows})
    return svgplot.interval_panels(
        panels, title="Conditional expected window cost difference by augmented stratum and backlog class",
        subtitle=f"E[D | S, Q] with S = group x simulated light level x smoothed grant delay (the light level is "
                 f"augmented information); Bonferroni t intervals across 36 cells; band: within ±tau = "
                 f"{results['design']['tau']}; positive favours the precise path",
        x_label="E[D] (window cost units)", band=results["design"]["tau"],
        legend=[(0, "backlog below 1000 us"), (1, "backlog of at least 1000 us")])


def full_history_figure(results: dict, key: str = "full_history") -> str:
    panels = []
    for condition, entry in results["conditions"].items():
        points = []
        for e, row in entry[key]["rows"].items():
            low, high = row["cells"]["low"], row["cells"]["high"]
            if low["draws"] < 2 or high["draws"] < 2:
                continue
            opposite = (low["mean"] > 0) != (high["mean"] > 0)
            points.append({"x": low["mean"], "y": high["mean"], "series": 1 if opposite else 0,
                           "tip": f"{condition} decision {e} ({row['bin']}): low {low['mean']:+.2f} "
                                  f"({low['draws']} draws), high {high['mean']:+.2f} ({high['draws']} draws), "
                                  f"{row['status']}"})
        panels.append({"title": f"{condition}: {len(points)} fixed prefixes with two draws in each class",
                       "points": points})
    return svgplot.scatter_panels(
        panels, title="Fixed-prefix redraw: the hidden queue under one fixed prefix",
        subtitle="Mean D over redraws that keep the leader's view and history and a fixed extra world state; "
                 "detections of this procedure, not the natural rate given the legal history",
        x_label="mean D, backlog below 1000 us", y_label="mean D, backlog of at least 1000 us",
        legend=[(0, "same sign"), (1, "opposite point estimates")])


def policy_figure(results: dict) -> str:
    panels = []
    for condition, entry in results["conditions"].items():
        rows = []
        for name, contrast in entry["policies"]["contrasts"].items():
            i = contrast["interval"]
            if i is None:
                continue
            rows.append({"label": f"{contrast['rule']} − {contrast['reference']}"[:30], "mean": i["mean"],
                         "low": i["low"], "high": i["high"], "series": 3 if contrast["rule"].endswith("free_q") else 0,
                         "tip": f"{condition}, {contrast['meaning']}: {i['mean']:+.5f} [{i['low']:+.5f}, "
                                f"{i['high']:+.5f}], n = {i['n']}"})
        panels.append({"title": f"{condition} ({entry['policies']['complete_episodes']} episodes)", "rows": rows})
    return svgplot.interval_panels(
        panels, title="Whole-episode gains of the selected rules, paired by scenario",
        subtitle=f"J(reference) - J(rule), 95% t intervals; positive favours the rule; band: within ±delta_J = {DELTA_J}",
        x_label="gain in J", band=DELTA_J, legend=[(0, "rules"), (3, "diagnostic")])


def command_figures(args: argparse.Namespace) -> int:
    results = read_json(Path(args.results))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, figure in (("study002_cells.svg", cells_figure), ("study002_full_history.svg", full_history_figure),
                         ("study002_policies.svg", policy_figure)):
        (out / name).write_text(figure(results), encoding="utf-8", newline="\n")
    print(f"figures -> {out}")
    return 0


def command_replay(args: argparse.Namespace) -> int:
    """Rerun one naturally sampled opportunity of design A and check it against its committed record."""
    protocol = read_json(Path(args.protocol))
    protocol_sha = sha256_file(Path(args.protocol))
    namespace = protocol["heldout"]["namespace"]
    if source_digest() != protocol["inputs"]["source_sha256"]:
        print("note: the code differs from the frozen code; the replay checks that it reproduces the record")
    document = read_json(Path(args.heldout) / f"{args.condition}_design_a.json")
    check_head(document, protocol_sha, protocol, args.condition, "design-a")
    records = {r["episode"]: r for r in document["records"]}
    episode = args.episode if args.episode is not None else min(e for e, r in records.items() if r["status"] == "ok")
    record = records[episode]
    options = [b for b in record["branches"] if (args.stratum is None or b["stratum"] == args.stratum)
               and (args.backlog_class is None or b["class"] == args.backlog_class)]
    if not options:
        raise ValueError("no branch of that episode matches")
    branch = options[0]
    design = protocol["design"]
    config = config_from_dict(protocol["configs"][args.condition])
    spec = dict(design["spec"], groups=config.groups)
    common = {"config": protocol["configs"][args.condition], "namespace": namespace, "condition": args.condition,
              "episode": episode, "method": protocol["baseline"]}
    c._init(str(PROFILE_PATH))
    base = c._run(dict(common, key="baseline"))
    decision = next(d for d in base["decisions"] if (d["group"], d["tick"]) == (branch["group"], branch["tick"]))
    fork = c._run(dict(common, key="fast", forced=[(branch["group"], branch["tick"], "fast")],
                       stop_tick=branch["tick"] + design["window"] + 1, pick=[branch["group"], branch["tick"]]))
    cells, _ = c.cell_counts(base["decisions"], config, design["window"], spec, design["threshold_us"])
    plan = c.plan_branches(base["decisions"], config, design["window"], spec, design["threshold_us"],
                           f"{namespace}/{args.condition}/{episode}/design-a")
    cell = ("|".join(c.stratum(decision, spec)), c.backlog_class(decision["backlog"]["total_us"], design["threshold_us"]))
    planned = plan[(c.stratum(decision, spec), cell[1])]
    difference = c.paired_difference(base["stage_costs"], fork["stage_costs"], config.warmup_ticks, branch["tick"],
                                     design["window"])
    # D is the difference of two window costs; rounding scales with them, not with D.
    scale = (c.window_cost(base["stage_costs"], config.warmup_ticks, branch["tick"], design["window"])
             + c.window_cost(fork["stage_costs"], config.warmup_ticks, branch["tick"], design["window"]))
    counts = {}
    for (s, q), members in cells.items():
        counts.setdefault("|".join(s), {})[q] = len(members)
    # Discrete records must match exactly in any environment; the derived floats J and D by the criterion of
    # ``numeric.reproduces`` (see that module for its basis).
    checks = {"decision table digest": table_digest(base["decisions"]) == record["decisions_sha256"],
              "airtime ledger and event counts": (base["ledger"], base["counts"]) == (record["ledger"],
                                                                                       record["run_counts"]),
              "cell counts": counts == record["counts"],
              "cell of the opportunity": cell == (branch["stratum"], branch["class"]),
              "drawn by the frozen plan": (planned["group"], planned["tick"]) == (branch["group"], branch["tick"]),
              "true backlog": decision["backlog"] == branch["backlog"],
              "fast path forced from the same history": fork["decisions"][0]["action"] == "fast"
              and digest(identity(fork["decisions"][0])) == digest(identity(decision)),
              "baseline cost": reproduces(base["cost"], record["cost"]),
              "paired difference": reproduces(difference, branch["D"], scale)}
    print(f"{args.condition} episode {episode}: leader g{branch['group']} tick {branch['tick']} ({branch['bin']}), "
          f"cell {cell[0]} / {cell[1]} backlog {decision['backlog']['total_us']} us")
    print(f"  view: {json.dumps(identity(decision)['view'], sort_keys=True)}")
    print(f"  D = J(fast) - J(precise) over ticks {branch['tick'] + 1}..{branch['tick'] + design['window']}: "
          f"{difference:+.6f} (record {branch['D']:+.6f}; off by {difference - branch['D']:.1e}, window costs "
          f"{scale:.3f})")
    print(f"  J of the baseline: {base['cost']!r} (record {record['cost']!r}; off by {base['cost'] - record['cost']:.1e})")
    for name, ok in checks.items():
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    return 0 if all(checks.values()) else 1


# --- command line --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def add_workers(sub):
        sub.add_argument("--workers", type=int, default=8)

    benchmark = commands.add_parser("benchmark", help="print the hand-computable two-state cases")
    benchmark.set_defaults(run=command_benchmark)
    calibrate = commands.add_parser("calibrate", help="baselines and a uniform branch sample on calibration episodes")
    calibrate.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    calibrate.add_argument("--episodes", type=int, default=60)
    calibrate.add_argument("--per-episode", type=int, default=12)
    calibrate.add_argument("--out", default=str(STUDY_DIR / "calibration"))
    add_workers(calibrate)
    calibrate.set_defaults(run=command_calibrate)
    summary = commands.add_parser("calibration-summary", help="judge windows, strata and thresholds on calibration")
    summary.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    summary.add_argument("--calibration", default=str(STUDY_DIR / "calibration"))
    summary.add_argument("--threshold-us", type=int, default=DESIGN["threshold_us"])
    summary.add_argument("--window", type=int, default=DESIGN["window"])
    summary.add_argument("--tau", type=float, default=DESIGN["tau"])
    summary.add_argument("--alpha", type=float, default=DESIGN["alpha"])
    summary.add_argument("--min-units", type=int, default=DESIGN["min_units"])
    summary.add_argument("--out", default=str(STUDY_DIR / "calibration" / "summary.json"))
    summary.set_defaults(run=command_calibration_summary)
    redraw = commands.add_parser("redraw", help="pilot the full-history construction on calibration episodes")
    redraw.add_argument("--condition", default="slow_cpu")
    redraw.add_argument("--namespace", default=CALIBRATION)
    redraw.add_argument("--first", type=int, default=1000)
    redraw.add_argument("--decisions", type=int, default=16)
    redraw.add_argument("--accepted", type=int, default=DESIGN["full_history"]["accepted"])
    redraw.add_argument("--quota", type=int, default=DESIGN["full_history"]["quota"])
    redraw.add_argument("--cap", type=int, default=DESIGN["full_history"]["cap"])
    redraw.add_argument("--batch", type=int, default=DESIGN["full_history"]["batch"])
    redraw.add_argument("--window", type=int, default=DESIGN["window"])
    redraw.add_argument("--threshold-us", type=int, default=DESIGN["threshold_us"])
    redraw.add_argument("--salt", default=DESIGN["full_history"]["salt"])
    redraw.add_argument("--out", default=str(STUDY_DIR / "calibration" / "full_history_pilot.json"))
    add_workers(redraw)
    redraw.set_defaults(run=command_redraw)
    tune = commands.add_parser("tune", help="equal candidates per rule family, judged in closed loop")
    tune.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    tune.add_argument("--out", default=str(STUDY_DIR / "tuning.json"))
    add_workers(tune)
    tune.set_defaults(run=command_tune)
    freeze = commands.add_parser("freeze", help="write the protocol from the design and the tuning")
    freeze.add_argument("--tuning", default=str(STUDY_DIR / "tuning.json"))
    freeze.add_argument("--memory-limit-mb", type=int, default=4096)
    freeze.add_argument("--allow-uncommitted", action="store_true")
    add_workers(freeze)
    freeze.set_defaults(run=command_freeze)
    heldout = commands.add_parser("heldout", help="run the frozen design on held-out episodes")
    heldout.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    heldout.add_argument("--stages", nargs="+", default=["design-a", "full-history", "policies"],
                         choices=["design-a", "full-history", "policies"])
    heldout.add_argument("--allow-uncommitted", action="store_true")
    heldout.add_argument("--out", default=str(HELDOUT_DIR))
    add_workers(heldout)
    heldout.set_defaults(run=command_heldout)
    analyze_parser = commands.add_parser("analyze", help="rebuild every estimate from the committed episode records")
    analyze_parser.add_argument("--protocol", default=str(PROTOCOL_PATH))
    analyze_parser.add_argument("--heldout", default=str(HELDOUT_DIR))
    analyze_parser.add_argument("--audit", default=str(REVISION_DIR / "audit"),
                                help="frozen-code reruns of the policy verification episodes ('' for none)")
    analyze_parser.add_argument("--out", default=str(REVISION_DIR / "reanalysis.json"))
    analyze_parser.set_defaults(run=command_analyze)
    tables = commands.add_parser("tables", help="render the result tables")
    tables.add_argument("--results", default=str(STUDY_DIR / "results.json"))
    tables.add_argument("--out", default=str(STUDY_DIR / "tables.md"))
    tables.set_defaults(run=command_tables)
    figures = commands.add_parser("figures", help="render the report figures")
    figures.add_argument("--results", default=str(STUDY_DIR / "results.json"))
    figures.add_argument("--out", default=str(Path("docs") / "reports" / "figures"))
    figures.set_defaults(run=command_figures)
    replay = commands.add_parser("replay", help="rerun one sampled opportunity and check its record")
    replay.add_argument("--condition", default="slow_cpu")
    replay.add_argument("--episode", type=int)
    replay.add_argument("--stratum")
    replay.add_argument("--backlog-class", choices=["low", "high"])
    replay.add_argument("--protocol", default=str(PROTOCOL_PATH))
    replay.add_argument("--heldout", default=str(HELDOUT_DIR))
    replay.set_defaults(run=command_replay)
    dry = commands.add_parser("dry-run", help="rehearse every held-out stage on spare calibration episodes")
    dry.add_argument("--first", type=int, default=2000)
    dry.add_argument("--episodes", type=int, default=6)
    dry.add_argument("--decisions", type=int, default=3)
    dry.add_argument("--out", default=str(RUNS_DIR / "dryrun"))
    add_workers(dry)
    dry.set_defaults(run=command_dry_run)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
