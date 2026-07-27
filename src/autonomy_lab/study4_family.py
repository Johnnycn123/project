"""STUDY-004 calibration and held-out runs.

* ``train`` runs, per condition and cell, the fixed anchors on the training episodes, keeps the best as the cell's
  base action, records a uniform draw of eligible decisions and forces each alternative there; the window-cost
  contrasts D are the training records of both candidate methods (``calibration/train-<role>.json.gz``).
* ``select`` builds every cell's equal-budget family from those records (anchors; tables of the ranking method of
  STUDY-002 and STUDY-003; rules of the contrast regression, ``contrast_model``), without duplicates, evaluates every
  candidate on whole selection episodes and keeps the lowest mean cost (``calibration/select.json.gz``).
* ``pilot`` runs the held-out plan on fresh episodes to size the held-out sample (``calibration/pilot.json.gz``).
* ``freeze`` writes ``protocol.json``, which must be committed before ``heldout`` runs every frozen rule of both
  families and the diagnostic arms in resumable chunks (``heldout/``), and ``horizon`` reruns the calibrated arms over
  a longer horizon.
"""

from __future__ import annotations

import argparse
import math
import time
import uuid
from dataclasses import replace
from pathlib import Path

from . import contrast_model as cm
from . import ladder_profile as lp
from . import stats
from . import study3 as s3
from . import study4 as s4
from .conditional import local_view, window_cost
from .enumeration import Action
from .fleet import Method, Policy, rich_features
from .numeric import ordered_sum
from .study import config_to_dict, digest, method_from_dict, read_json, sha256_file, source_digest, write_json

CALIBRATION_DIR = s4.STUDY_DIR / "calibration"
SELECT_PATH = CALIBRATION_DIR / "select.json.gz"
PILOT_PATH = CALIBRATION_DIR / "pilot.json.gz"
PROTOCOL_PATH = s4.STUDY_DIR / "protocol.json"
HELDOUT_DIR = s4.STUDY_DIR / "heldout"
CHUNK_DIR = s4.RUNS_DIR / "heldout_chunks"

INFOS = ("silent", "null", "quantized", "free")
ACTION_SETS = s3.ACTION_SETS
CELLS = [f"{actions}-{info}" for actions in ACTION_SETS for info in INFOS]
NAMESPACES = {"train": "study004-train", "select": "study004-select", "pilot": "study004-pilot",
              "dry_run": "study004-dryrun", "heldout": "study004-heldout"}
BUDGET = {"train_episodes": 40, "train_decisions": 48, "window": s3.WINDOW, "candidates": 20, "shared_old": 4,
          "shared_new": 4, "select_episodes": 60, "pilot_episodes": 24, "dry_run_episodes": 3, "chunk_episodes": 10}
# The contrast regression's ordered (penalty, margin) list: a cell's own rules come from it in this order, and the
# shared pure-history rules from its first two entries, fitted on the silent and on the null records.
GRID = [(30.0, 0.0), (3.0, 0.0), (300.0, 0.0), (30.0, 0.05), (3.0, 0.05), (30.0, 0.15), (3.0, 0.15),
        (300.0, 0.05), (300.0, 0.15)]
SHARED_GRID = GRID[:2]
SPEC_OF = {"silent": "history", "null": "timing", "quantized": "symbol", "free": "symbol"}
STRIP = ("group", "tick", "sample_us", "dark", "skipped", "bin", "view")


def train_path(role: str) -> Path:
    return CALIBRATION_DIR / f"train-{role}.json.gz"


def cell_parts(cell: str) -> tuple[str, str]:
    actions, info = cell.split("-")
    if actions not in ACTION_SETS or info not in INFOS:
        raise ValueError(f"unknown cell {cell!r}")
    return actions, info


def view_of(decision: dict):
    return local_view(decision)


# --- training ----------------------------------------------------------------------------------------------------


def _checkpoint(name: str) -> Path:
    return s4.RUNS_DIR / "train" / f"{name}.json.gz"


def _cached_pool(name: str, tasks: list[dict], workers: int, source: str) -> list[dict]:
    """Run ``tasks`` once: a checkpoint of the same tasks and run digest is reused after an interruption."""
    path = _checkpoint(name)
    key = digest([t["key"] for t in tasks])
    if path.exists():
        saved = lp.read_gz(path)
        if saved["run_sha256"] == source and saved["tasks_sha256"] == key:
            return saved["results"]
    results = s4.run_pool(tasks, workers, {"ladder": str(s4.PROFILE_PATH)})
    s4.run_unchanged(source)
    lp.write_gz(path, {"run_sha256": source, "tasks_sha256": key, "results": results})
    return results


def command_train(args: argparse.Namespace) -> int:
    source, started = s4.run_digest(), time.perf_counter()
    episodes = list(range(BUDGET["train_episodes"]))
    namespace, window = NAMESPACES["train"], BUDGET["window"]
    for role in args.roles:
        c = s4.condition(role)
        config, config_dict = c["config"], config_to_dict(c["config"])
        anchor_tasks = [s4.task(["anchor", cell, a, e], config_dict, namespace, c["name"], e,
                                s3.cell_method(cell, s3.anchor_policy(a), c["thresholds_us"]))
                        for cell in CELLS for a in ACTION_SETS[cell_parts(cell)[0]] for e in episodes]
        anchors = _cached_pool(f"{role}-anchors", anchor_tasks, args.workers, source)
        document = {"condition": {k: v for k, v in c.items() if k != "config"}, "namespace": namespace,
                    "episodes": episodes, "budget": BUDGET, "run_sha256": source, "cells": {}}
        runs = len(anchor_tasks)
        for cell in CELLS:
            actions, info = cell_parts(cell)
            options = ACTION_SETS[actions]
            costs = {a: [r["cost"] for r in anchors if r["key"][1] == cell and r["key"][2] == a] for a in options}
            means = {a: s3._mean(costs[a]) for a in options}
            base = min(options, key=lambda a: (means[a], options.index(a)))
            base_method = s3.cell_method(cell, s3.anchor_policy(base), c["thresholds_us"])
            base_tasks = [s4.task(["base", cell, e], config_dict, namespace, c["name"], e, base_method, record=True,
                                  keep=["cost"], sample={"seed": [namespace, c["name"], cell, e],
                                                         "count": BUDGET["train_decisions"], "window": window})
                          for e in episodes]
            bases = {r["key"][2]: r for r in _cached_pool(f"{role}-{cell}-bases", base_tasks, args.workers, source)}
            branch_tasks = [s4.task(["branch", cell, e, d["group"], d["tick"], alt], config_dict, namespace,
                                    c["name"], e, base_method, record=True, forced=[[d["group"], d["tick"], alt]],
                                    stop_tick=d["tick"] + window + 1, pick=[d["group"], d["tick"]])
                            for e, run in bases.items() for d in run["decisions"] for alt in options if alt != base]
            branches = _cached_pool(f"{role}-{cell}-branches", branch_tasks, args.workers, source)
            runs += len(base_tasks) + len(branch_tasks)
            rows, mismatches = [], 0
            for branch in branches:
                _, _, e, group, tick, alternative = branch["key"]
                original = next(d for d in bases[e]["decisions"] if (d["group"], d["tick"]) == (group, tick))
                forced = branch["decisions"][0]
                same = (forced["view"] == original["view"] and forced["history"] == original["history"]
                        and forced["action"] == alternative and forced["forced"])
                mismatches += not same
                rows.append({"episode": e, "group": group, "tick": tick, "alternative": alternative,
                             "key": s3.decision_key(original, info),
                             "D": window_cost(branch["stage_costs"], config.warmup_ticks, tick, window)
                             - window_cost(bases[e]["stage_costs"], config.warmup_ticks, tick, window)})
            if mismatches:
                raise RuntimeError(f"{role} {cell}: {mismatches} branches did not share their baseline's prefix")
            decisions = [{"episode": e, **{k: d[k] for k in STRIP if k in d}}
                         for e, run in sorted(bases.items()) for d in run["decisions"]]
            document["cells"][cell] = {"anchor_costs": costs, "anchor_means": means, "base": base,
                                       "decisions": decisions, "rows": rows,
                                       "ranking": s3.rank_cell(cell, base, rows)}
            print(f"{role} {cell:22s} base {base:11s} {len(rows)} branches", flush=True)
        s4.run_unchanged(source)
        document.update(runs=runs, wall_s=time.perf_counter() - started, workers=args.workers)
        content = lp.write_gz(train_path(role), document)
        print(f"trained {role}: {runs} runs -> {train_path(role)} (content sha256 {content[:16]})", flush=True)
    return 0


# --- families -----------------------------------------------------------------------------------------------------


def training_views(train: dict, actions: str) -> list:
    """Every recorded base decision of an action set's cells, in a fixed order: the probe set of signatures."""
    out = []
    for info in INFOS:
        out += [view_of(d) for d in train["cells"][f"{actions}-{info}"]["decisions"]]
    return out


def signature(method: dict, views: list) -> tuple:
    m = method_from_dict(method)
    return tuple(m.policy.decide(v, m.progressive).value for v in views)


def specs(train: dict) -> dict:
    """Cut points of the contrast regression: quartiles over every recorded base decision of the condition."""
    views = [view_of(d) for cell in CELLS for d in train["cells"][cell]["decisions"]]
    values: dict = {}
    for view in views:
        for name, value in rich_features(view).items():
            values.setdefault(name, []).append(value)
    return {name: cm.feature_spec(values, timing=name != "history", symbol=name == "symbol")
            for name in ("history", "timing", "symbol")}


def contrast_rows(train: dict, cell: str) -> list[dict]:
    decisions = {(d["episode"], d["group"], d["tick"]): d for d in train["cells"][cell]["decisions"]}
    return [{"view": view_of(decisions[(r["episode"], r["group"], r["tick"])]), "alternative": r["alternative"],
             "D": r["D"]} for r in train["cells"][cell]["rows"]]


def nested(ranking: list, k: int) -> list:
    return [[item["key"], item["alternative"]] for item in ranking[:k]]


def build_families(train: dict, thresholds) -> dict:
    """Every cell's candidates, in order, without two of the same behaviour on the training views.

    Anchors first; then, shared by the four cells of an action set, nested tables of the null and the silent
    rankings, alternately from k = 1 (STUDY-003's rule, each with its own base), and pure-history contrast rules
    fitted on the silent and the null records at the first two grid points; then the cell's own rules, alternately
    the contrast regression at the next grid point and the ranking's next deeper table, history only for silent,
    with the broadcast's age for null, with the age and the symbol for quantized and free. A candidate whose actions
    on every training view equal an earlier one's is left out and logged, never counted."""
    feature_specs = specs(train)
    fits: dict = {}

    def fit(cell: str, spec_name: str, penalty: float) -> dict:
        key = (cell, spec_name, penalty)
        if key not in fits:
            actions, _ = cell_parts(cell)
            base = train["cells"][cell]["base"]
            fits[key] = cm.fit_contrasts(contrast_rows(train, cell), feature_specs[spec_name],
                                         [a for a in ACTION_SETS[actions] if a != base], penalty)
        return fits[key]

    families = {}
    for actions in ACTION_SETS:
        views = training_views(train, actions)
        ranked = {info: train["cells"][f"{actions}-{info}"] for info in INFOS}
        shared_old, seen = [], set()
        for k in range(1, max(len(ranked[i]["ranking"]) for i in ("null", "silent")) + 1):
            for source in ("null", "silent"):
                if k <= len(ranked[source]["ranking"]) and len(shared_old) < BUDGET["shared_old"]:
                    table = nested(ranked[source]["ranking"], k)
                    key = (ranked[source]["base"], tuple(map(tuple, table)))
                    if key not in seen:
                        seen.add(key)
                        shared_old.append({"kind": "shared_old", "source": source, "k": k,
                                           "base": ranked[source]["base"], "actions": table})
        shared_new = [{"kind": "shared_new", "source": source, "penalty": p, "margin": m,
                       "base": ranked[source]["base"]}
                      for p, m in SHARED_GRID for source in ("silent", "null")]
        for info in INFOS:
            cell = f"{actions}-{info}"
            split = s3.INFOS[info]["split"]
            entries, log, signatures = [], [], {}

            def offer(entry: dict, method: dict) -> bool:
                sig = signature(method, views)
                if sig in signatures:
                    log.append({**{k: v for k, v in entry.items() if k != "actions"}, "duplicate_of": signatures[sig]})
                    return False
                signatures[sig] = len(entries)
                entries.append({"index": len(entries), **entry, "method": method,
                                "switched_on_training_views": sum(a != entry.get("base", a) for a in sig)})
                return True

            for a in ACTION_SETS[actions]:
                offer({"kind": "anchor", "action": a}, s3.cell_method(cell, s3.anchor_policy(a), thresholds))
            for rule in shared_old:
                offer(rule, s3.cell_method(cell, s3.table_policy("silent", rule["base"], rule["actions"]), thresholds))
            new_count = 0
            for rule in shared_new:
                if new_count == BUDGET["shared_new"]:
                    break
                source_cell = f"{actions}-{rule['source']}"
                policy = cm.rule(rule["base"], fit(source_cell, "history", rule["penalty"]),
                                 feature_specs["history"], rule["margin"])
                new_count += offer(rule, s3.cell_method(cell, policy, thresholds))
            own_new = iter(GRID)
            own_old = iter(range(1, len(ranked[info]["ranking"]) + 1))
            base = ranked[info]["base"]
            turn = "new"
            exhausted = set()
            while len(entries) < BUDGET["candidates"] and len(exhausted) < 2:
                if turn == "new" and "new" not in exhausted:
                    point = next(own_new, None)
                    if point is None:
                        exhausted.add("new")
                    else:
                        policy = cm.rule(base, fit(cell, SPEC_OF[info], point[0]), feature_specs[SPEC_OF[info]],
                                         point[1])
                        offer({"kind": "own_new", "source": info, "penalty": point[0], "margin": point[1],
                               "base": base, "spec": SPEC_OF[info]}, s3.cell_method(cell, policy, thresholds))
                elif turn == "old" and "old" not in exhausted:
                    k = next(own_old, None)
                    if k is None:
                        exhausted.add("old")
                    else:
                        table = nested(ranked[info]["ranking"], k)
                        offer({"kind": "own_old", "source": info, "k": k, "base": base, "actions": table},
                              s3.cell_method(cell, s3.table_policy(info, base, table), thresholds))
                turn = "old" if turn == "new" else "new"
            families[cell] = {"candidates": entries, "duplicates": log, "split": split,
                              "distinct": len(entries)}
    fit_summary = {f"{cell}|{spec}|{penalty}": {alt: {k: v[k] for k in ("intercept", "records", "tokens",
                                                                          "residual_sd")}
                                                 for alt, v in f.items()}
                   for (cell, spec, penalty), f in sorted(fits.items())}
    return {"families": families, "specs": {k: {"history_cuts": [[n, list(c)] for n, c in v["history_cuts"]],
                                                "split": v["split"], "interactions": list(v["interactions"])}
                                            for k, v in feature_specs.items()},
            "fits": fit_summary}


# --- what a candidate reacts to, on recorded legal views -----------------------------------------------------------


def coarse_key(view) -> tuple:
    """STUDY-002's coarse stratum: the group and the smoothed grant delay against 700 us."""
    return view.group, rich_features(view)["smoothed_delay_us"] >= 700.0


def capability(method: dict, views: list) -> dict:
    """Recorded legal views with the same coarse key and symbol on which the rule acts differently, and one view on
    which changing only the delivered symbol changes the action."""
    m = method_from_dict(method)
    decide = lambda v: m.policy.decide(v, m.progressive).value
    history = None
    seen: dict = {}
    for view in views:
        if view.dark:
            continue
        key = (coarse_key(view), view.feedback[0] if view.feedback else None)
        action = decide(view)
        first = seen.setdefault(key, (view, action))
        if first[1] != action:
            history = {"coarse_key": list(key[0]), "symbol": key[1],
                       "views": [_describe(first[0]), _describe(view)], "actions": [first[1], action]}
            break
    symbol = None
    for view in views:
        if view.dark or view.feedback is None:
            continue
        taken = {s: decide(replace(view, feedback=(s,) + tuple(view.feedback[1:]))) for s in (0, 1, 2)}
        if len(set(taken.values())) > 1:
            symbol = {"view": _describe(view), "actions_by_symbol": taken}
            break
    actions = {decide(v) for v in views}
    return {"history": history is not None, "symbol": symbol is not None, "readiness": "progressive" in actions,
            "history_example": history, "symbol_example": symbol}


def _describe(view) -> dict:
    values = rich_features(view)
    return {"group": view.group, "now_us": view.now_us, "feedback": list(view.feedback) if view.feedback else None,
            **{k: values[k] for k in ("smoothed_delay_us", "last_delay_us", "cpu_backlog_us", "since_grant_us",
                                      "since_ack_us", "feedback_age_us", "outstanding", "data_started", "held")}}


# --- selection ------------------------------------------------------------------------------------------------------


def command_select(args: argparse.Namespace) -> int:
    source, started = s4.run_digest(), time.perf_counter()
    episodes = list(range(BUDGET["select_episodes"]))
    namespace = NAMESPACES["select"]
    document = {"namespace": namespace, "episodes": episodes, "budget": BUDGET, "grid": GRID, "run_sha256": source,
                "conditions": {}}
    for role in args.roles:
        train = lp.read_gz(train_path(role))
        if train["run_sha256"] != source:
            raise SystemExit(f"the code changed since training {role}; train again")
        c = s4.condition(role)
        built = build_families(train, c["thresholds_us"])
        config_dict = config_to_dict(c["config"])
        tasks = [s4.task([cell, entry["index"], e], config_dict, namespace, c["name"], e, entry["method"],
                         keep=["cost", "ledger", "counts", "diagnostics"], diagnose=True)
                 for cell in CELLS for entry in built["families"][cell]["candidates"] for e in episodes]
        runs = {tuple(r["key"]): r for r in _cached_pool(f"{role}-select", tasks, args.workers, source)}
        out = {"condition": {k: v for k, v in c.items() if k != "config"}, "train_sha256": sha256_file(train_path(role)),
               "specs": built["specs"], "fits": built["fits"], "cells": {}, "runs": len(tasks)}
        for cell in CELLS:
            actions, info = cell_parts(cell)
            views = training_views(train, actions)
            family = built["families"][cell]
            for entry in family["candidates"]:
                mine = [runs[(cell, entry["index"], e)] for e in episodes]
                entry["costs"] = [r["cost"] for r in mine]
                entry["mean_J"] = s3._mean(entry["costs"])
                counts: dict = {}
                for r in mine:
                    for key, value in r["diagnostics"]["counts"].items():
                        if key.startswith(("frames|", "message_changed|", "sent|")):
                            counts[key] = counts.get(key, 0) + value
                entry["triggered"] = counts
                entry["capability"] = capability(entry["method"], views)
            candidates = family["candidates"]
            selected = min(candidates, key=lambda x: (x["mean_J"], x["index"]))
            old = [x for x in candidates if x["kind"] in ("anchor", "shared_old", "own_old")]
            new = [x for x in candidates if x["kind"] in ("anchor", "shared_new", "own_new")]
            best_old = min(old, key=lambda x: (x["mean_J"], x["index"]))
            best_new = min(new, key=lambda x: (x["mean_J"], x["index"]))
            out["cells"][cell] = {**family, "selected": selected["index"], "best_old": best_old["index"],
                                  "best_new": best_new["index"],
                                  "new_minus_old_J": best_new["mean_J"] - best_old["mean_J"],
                                  "base": train["cells"][cell]["base"]}
            print(f"{role} {cell:22s} {family['distinct']:2d} distinct, selected {selected['index']:2d} "
                  f"({selected['kind']}) J {selected['mean_J']:.5f}; new - old {best_new['mean_J'] - best_old['mean_J']:+.5f}",
                  flush=True)
        document["conditions"][role] = out
    s4.run_unchanged(source)
    document["wall_s"] = time.perf_counter() - started
    content = lp.write_gz(SELECT_PATH, document)
    print(f"selected -> {SELECT_PATH} (content sha256 {content[:16]})")
    return 0


# --- the held-out plan -----------------------------------------------------------------------------------------------


def _named(method: dict, name: str) -> dict:
    return {**method, "name": name}


def arm_plan(select: dict) -> dict:
    """Every held-out arm: both families in full, the null and free winners, the constant-symbol arm M on the
    quantized winner, and the oracle reference out of the families, per condition and action set."""
    arms = {}
    for role, entry in select["conditions"].items():
        thresholds = entry["condition"]["thresholds_us"]
        for actions in ACTION_SETS:
            for info in ("silent", "quantized"):
                cell = f"{actions}-{info}"
                for candidate in entry["cells"][cell]["candidates"]:
                    arm = f"{role}/{cell}/{candidate['index']:02d}"
                    arms[arm] = {"role": role, "actions": actions, "family": "A" if info == "silent" else "B",
                                 "cell": cell, "candidate": candidate["index"], "kind": candidate["kind"],
                                 "method": _named(candidate["method"], arm),
                                 "selection_mean_J": candidate["mean_J"],
                                 "winner": candidate["index"] == entry["cells"][cell]["selected"]}
            for info in ("null", "free"):
                cell = f"{actions}-{info}"
                index = entry["cells"][cell]["selected"]
                arm = f"{role}/{cell}/{index:02d}"
                arms[arm] = {"role": role, "actions": actions, "family": info, "cell": cell, "candidate": index,
                             "kind": entry["cells"][cell]["candidates"][index]["kind"],
                             "method": _named(entry["cells"][cell]["candidates"][index]["method"], arm), "winner": True}
            quantized = entry["cells"][f"{actions}-quantized"]
            winner = quantized["candidates"][quantized["selected"]]["method"]
            arm = f"{role}/{actions}-constant"
            arms[arm] = {"role": role, "actions": actions, "family": "M", "cell": f"{actions}-quantized",
                         "candidate": quantized["selected"], "kind": "constant",
                         "method": {**winner, "name": arm, "feedback": "constant"}, "winner": True}
            low = "progressive" if actions == "progressive" else "fast"
            arm = f"{role}/{actions}-oracle"
            oracle = Method(arm, actions == "progressive", "silent",
                            Policy("oracle", threshold=float(thresholds[1]), low=Action(low), high=Action.PRECISE),
                            oracle=True).describe()
            arms[arm] = {"role": role, "actions": actions, "family": "oracle", "cell": None, "candidate": None,
                         "kind": "oracle", "method": oracle, "winner": False}
    return arms


def detailed(spec: dict) -> bool:
    """Arms whose held-out runs keep the full diagnostics: winners, the diagnostic arms and the anchors."""
    return spec["winner"] or spec["family"] in ("null", "free", "M", "oracle") or spec["kind"] == "anchor"


def run_tasks(arms: dict, conditions: dict, namespace: str, episodes: list, *, ticks: int | None = None) -> list:
    tasks = []
    for arm, spec in arms.items():
        c = conditions[spec["role"]]
        config = dict(c["config"]) if isinstance(c["config"], dict) else config_to_dict(c["config"])
        if ticks is not None:
            config["ticks"] = ticks
        keep = ["cost", "group_costs", "metrics", "counts", "ledger"] + (["diagnostics"] if detailed(spec) else [])
        tasks += [s4.task([arm, e], config, namespace, c["name"], e, spec["method"], keep=keep,
                          diagnose=detailed(spec)) for e in episodes]
    return tasks


# --- pilot ----------------------------------------------------------------------------------------------------------


SAMPLE_SIZE = {"target_half_width": s4.DELTA_J / 4, "alpha": 0.05, "min": 200, "max": 400}


def family_costs(costs: dict, arms: dict, role: str, actions: str) -> tuple:
    silent = [a for a, s in arms.items() if s["role"] == role and s["actions"] == actions and s["family"] == "A"]
    paid = [a for a, s in arms.items() if s["role"] == role and s["actions"] == actions and s["family"] == "B"]
    a0 = next(a for a in silent if arms[a]["winner"])
    b0 = next(a for a in paid if arms[a]["winner"])
    return silent, paid, a0, b0


def command_pilot(args: argparse.Namespace) -> int:
    from . import family_bounds as fb
    source, started = s4.run_digest(), time.perf_counter()
    select = lp.read_gz(SELECT_PATH)
    if select["run_sha256"] != source:
        raise SystemExit("the code changed since selection")
    arms = arm_plan(select)
    conditions = {role: s4.condition(role) for role in select["conditions"]}
    episodes = list(range(BUDGET["pilot_episodes"]))
    tasks = run_tasks(arms, conditions, NAMESPACES["pilot"], episodes)
    runs = s4.run_pool(tasks, args.workers, {"ladder": str(s4.PROFILE_PATH)})
    s4.run_unchanged(source)
    costs: dict = {}
    for r in runs:
        costs.setdefault(r["key"][0], {})[r["key"][1]] = r["cost"]
    summary = {}
    for role in conditions:
        for actions in ACTION_SETS:
            silent, paid, a0, b0 = family_costs(costs, arms, role, actions)
            bounds = fb.episode_bounds(costs, silent, paid, a0, b0, episodes)
            sds = {name: stats.mean_interval(bounds[name]).sd for name in ("L", "U", "V0")}
            needed = {name: stats.episodes_for_half_width(max(sd, 1e-9), SAMPLE_SIZE["target_half_width"],
                                                          1 - SAMPLE_SIZE["alpha"], cap=SAMPLE_SIZE["max"])
                      for name, sd in sds.items()}
            summary[f"{role}/{actions}"] = {"sd": sds, "needed": needed,
                                            "mean": {n: s3._mean(bounds[n]) for n in ("L", "U", "V0")}}
    for role in conditions:
        v = {actions: [costs[family_costs(costs, arms, role, actions)[2]][e]
                       - costs[family_costs(costs, arms, role, actions)[3]][e] for e in episodes]
             for actions in ACTION_SETS}
        interaction = [a - b for a, b in zip(v["exclusive"], v["progressive"])]
        summary[f"{role}/I"] = {"sd": {"I": stats.mean_interval(interaction).sd},
                                "needed": {"I": stats.episodes_for_half_width(
                                    max(stats.mean_interval(interaction).sd, 1e-9), SAMPLE_SIZE["target_half_width"],
                                    1 - SAMPLE_SIZE["alpha"] / 3, cap=SAMPLE_SIZE["max"])}}
    needed = max([SAMPLE_SIZE["min"]] + [n for entry in summary.values() for n in entry["needed"].values()])
    wall = time.perf_counter() - started
    document = {"namespace": NAMESPACES["pilot"], "episodes": episodes, "run_sha256": source,
                "select_sha256": sha256_file(SELECT_PATH), "arms": len(arms), "runs": len(runs),
                "summary": summary, "sample_size_rule": SAMPLE_SIZE, "episodes_needed": min(needed, SAMPLE_SIZE["max"]),
                "per_run_wall_s": s3._mean(r["wall_s"] for r in runs), "wall_s": wall, "workers": args.workers,
                "peak_worker_memory_mb": max((r["peak_memory_mb"] or 0) for r in runs), **s4.environment(),
                "costs": costs}
    content = lp.write_gz(PILOT_PATH, document)
    for name, entry in summary.items():
        print(f"{name:22s} sd {({k: round(v, 5) for k, v in entry['sd'].items()})} -> {entry['needed']}")
    print(f"held-out episodes {document['episodes_needed']}; pilot {len(runs)} runs in {wall:.0f} s "
          f"({document['per_run_wall_s']:.2f} s per run) -> {PILOT_PATH} (content sha256 {content[:16]})")
    return 0


# --- the frozen protocol -------------------------------------------------------------------------------------------

LEVEL_PRIMARY = 1 - 0.05 / 3      # Bonferroni over V (exclusive), V (progressive) and I in each condition
BOUND_ALPHA = 0.05                # E L and E U hold together with probability at least 0.95
BOOTSTRAP = {"resamples": 10000, "seed": ["study004", "bounds"]}
HORIZON_TICKS = 440


def input_files(roles) -> dict:
    paths = {"opportunity": s4.OPPORTUNITY_PATH, "profile": s4.PROFILE_PATH, "antecedent_plan": s4.ANTECEDENT_PLAN_PATH,
             "antecedent": s4.ANTECEDENT_PATH, "select": SELECT_PATH, "pilot": PILOT_PATH}
    paths.update({f"train_{role}": train_path(role) for role in roles})
    return {name: {"path": str(path).replace("\\", "/"), "sha256": sha256_file(path)} for name, path in paths.items()}


def build_protocol(select: dict, pilot: dict, *, commit: str, workers: int) -> dict:
    arms = arm_plan(select)
    conditions = {}
    for role, entry in select["conditions"].items():
        c = s4.condition(role)
        conditions[role] = {"name": c["name"], "config": config_to_dict(c["config"]),
                            "thresholds_us": c["thresholds_us"]}
    episodes = pilot["episodes_needed"]
    families = {}
    for role in conditions:
        for actions in ACTION_SETS:
            silent, paid, a0, b0 = family_costs({}, arms, role, actions)
            families[f"{role}/{actions}"] = {"A": silent, "B": paid, "a0": a0, "b0": b0,
                                             "N": f"{role}/{actions}-null/{select['conditions'][role]['cells'][f'{actions}-null']['selected']:02d}",
                                             "M": f"{role}/{actions}-constant",
                                             "F": f"{role}/{actions}-free/{select['conditions'][role]['cells'][f'{actions}-free']['selected']:02d}",
                                             "oracle": f"{role}/{actions}-oracle"}
    return {
        "study": "STUDY-004", "kind": "frozen protocol",
        "question": "Under high load, within equal-budget finite families, can the best paid rule beat the best silent "
                    "rule in expected closed-loop cost by delta_J = 0.05, how much do the calibrated rules realise, and "
                    "how does the progressive action set change that?",
        "conditions": conditions, "families": families, "arms": arms, "arm_order": sorted(arms),
        "heldout": {"namespace": NAMESPACES["heldout"], "episodes": [0, episodes], "unit": "whole episode",
                    "chunk_episodes": BUDGET["chunk_episodes"], "stopping": "fixed sample size, no interim look",
                    "diagnose": "winners, anchors and diagnostic arms keep the full diagnostics"},
        "horizon": {"ticks": HORIZON_TICKS, "arms": "the calibrated S, N, Q and M arms of every condition and action "
                                                    "set, on the same held-out episodes; cost over every tick after "
                                                    "the warm-up; descriptive"},
        "inference": {
            "delta_J": s4.DELTA_J,
            "bounds": {"definition": "per held-out episode L = min_A J - J_b0 and U = J_a0 - min_B J; E L <= V* <= E U "
                                     "conditionally on the frozen families and winners",
                       "alpha": BOUND_ALPHA, "split": "one-sided t bounds at alpha/2 for E L (lower) and E U (upper)",
                       "tails": "a percentile bootstrap over episodes at the same levels must give the same reading, "
                                "otherwise the reading is undecided (tails)",
                       "bootstrap": BOOTSTRAP,
                       "reading": "supported when the lower bound of E L exceeds delta_J, excluded when the upper bound "
                                  "of E U is below delta_J, otherwise undecided",
                       "primary": "main/exclusive", "others": "the same reading, reported for the other three"},
            "simultaneous": {"definition": "V* = V0 - r_A + r_B; one-sided bounds for E V0 and every E(J_a0 - J_a), "
                                           "E(J_b0 - J_b), Bonferroni over all", "alpha": BOUND_ALPHA,
                             "status": "secondary, reported beside the primary bounds, never chosen after the fact"},
            "calibrated": {"contrasts": "V = J(S) - J(Q) per action set and I = V(exclusive) - V(progressive)",
                           "level": LEVEL_PRIMARY, "reading": "STUDY-003's: support, exclude or undecided against "
                                                              "delta_J; the sign of I by its interval"},
            "decomposition": "V = (S - N) + (N - M) + (M - Q) per episode; M equals Q when the quantized winner "
                             "ignores the symbol; descriptive 95% intervals",
            "descriptive": "the free-symbol diagnostic, the oracle reference, method increments (best contrast-"
                           "regression rule minus best ranking rule, anchors in both), the longer horizon and the "
                           "width sources are descriptive",
            "failures": "a failed or non-finite run of any planned arm stops the analysis of its condition and action "
                        "set; a missing candidate never shrinks a minimum",
            "antecedent": "H2 is judged conditionally only where the committed antecedent reading is covered"},
        "budget": BUDGET, "grid": GRID, "namespaces": NAMESPACES, "sample_size": {"rule": SAMPLE_SIZE,
                                                                                 "pilot": pilot["summary"],
                                                                                 "episodes": episodes},
        "inputs": {"run_sha256": s4.run_digest(), "source_sha256": source_digest(), "source_commit": commit,
                   "files": input_files(sorted(select["conditions"])), "workers": workers},
    }


def command_freeze(args: argparse.Namespace) -> int:
    select, pilot = lp.read_gz(SELECT_PATH), lp.read_gz(PILOT_PATH)
    if select["run_sha256"] != s4.run_digest() or pilot["run_sha256"] != s4.run_digest():
        raise SystemExit("the code changed since selection or the pilot")
    if not s3.committed(SELECT_PATH, PILOT_PATH, *(train_path(r) for r in s4.CONDITIONS), s4.ANTECEDENT_PATH):
        raise SystemExit("commit the calibration and the antecedent reading before freezing")
    protocol = build_protocol(select, pilot, commit=s3.git("rev-parse", "HEAD"), workers=args.workers)
    write_json(PROTOCOL_PATH, protocol)
    print(f"protocol -> {PROTOCOL_PATH}: {len(protocol['arms'])} arms x {protocol['heldout']['episodes'][1]} episodes")
    return 0


def check_inputs(protocol: dict) -> None:
    for name, entry in protocol["inputs"]["files"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise SystemExit(f"input {name} ({entry['path']}) is not the frozen one")


def load_protocol(require_commit: bool, path: Path = PROTOCOL_PATH) -> tuple[dict, str]:
    protocol = read_json(path)
    if require_commit and not s3.committed(path):
        raise SystemExit("commit the protocol before the held-out runs")
    if s4.run_digest() != protocol["inputs"]["run_sha256"]:
        raise SystemExit("the code that runs episodes is not the frozen code")
    check_inputs(protocol)
    return protocol, sha256_file(path)


# --- held-out runs in resumable chunks ------------------------------------------------------------------------------

RECORD_KEYS = ("cost", "group_costs", "metrics", "counts", "ledger", "diagnostics")


def run_heldout(protocol: dict, protocol_sha: str, workers: int, out: Path, chunks: Path, *, namespace: str | None = None,
                episodes: list | None = None, ticks: int | None = None, arms: list | None = None,
                label: str = "heldout") -> dict:
    """Every planned (arm, episode), in chunks of episodes saved as they finish; a chunk saved under the same protocol
    and code is not run again. Failures are kept for the frozen failure rule."""
    namespace = namespace or protocol["heldout"]["namespace"]
    first, last = protocol["heldout"]["episodes"]
    episodes = list(range(first, last)) if episodes is None else episodes
    names = arms or protocol["arm_order"]
    plan = {a: protocol["arms"][a] for a in names}
    size = protocol["heldout"]["chunk_episodes"]
    started, run_id = time.perf_counter(), uuid.uuid4().hex
    source = s4.run_digest()
    for index in range(0, len(episodes), size):
        part = episodes[index:index + size]
        path = chunks / f"{label}-{part[0]:04d}.json.gz"
        if path.exists():
            saved = lp.read_gz(path)
            if (saved["protocol_sha256"], saved["run_sha256"], saved["episodes"]) == (protocol_sha, source, part):
                continue
        tasks = run_tasks(plan, protocol["conditions"], namespace, part, ticks=ticks)
        results = s4.run_pool(tasks, workers, {"ladder": str(s4.PROFILE_PATH)}, allow_failures=True)
        s4.run_unchanged(source)
        lp.write_gz(path, {"protocol_sha256": protocol_sha, "run_sha256": source, "episodes": part,
                           "run_id": run_id, "results": results})
        print(f"{label}: episodes {part[0]}-{part[-1]} done, {time.perf_counter() - started:.0f} s", flush=True)
    records: dict = {a: [] for a in names}
    wall, memory, failed = 0.0, 0.0, 0
    for index in range(0, len(episodes), size):
        part = episodes[index:index + size]
        saved = lp.read_gz(chunks / f"{label}-{part[0]:04d}.json.gz")
        for r in saved["results"]:
            arm, e = r["key"]
            record = {"episode": e, "status": r["status"], "method_sha256": digest(plan[arm]["method"]),
                      "wall_s": r["wall_s"], "peak_memory_mb": r["peak_memory_mb"]}
            if r["status"] == "ok":
                record.update({k: r[k] for k in RECORD_KEYS if k in r})
            else:
                record["error"] = r["error"]
                failed += 1
            records[arm].append(record)
            wall += r["wall_s"]
            memory = max(memory, r["peak_memory_mb"] or 0)
    manifest = {"protocol_sha256": protocol_sha, "run_sha256": source, "source_sha256": source_digest(),
                "head_commit": s3.git("rev-parse", "HEAD"), "label": label, "namespace": namespace,
                "episodes": [episodes[0], episodes[-1] + 1], "ticks": ticks, "runs": sum(len(v) for v in records.values()),
                "failed_runs": failed, "run_wall_s_total": wall, "wall_s": time.perf_counter() - started,
                "workers": workers, "peak_worker_memory_mb": memory, **s4.environment(), "files": {}}
    for role in protocol["conditions"]:
        mine = {a: sorted(records[a], key=lambda r: r["episode"]) for a in names if plan[a]["role"] == role}
        if not mine:
            continue
        document = {"protocol_sha256": protocol_sha, "run_sha256": source, "label": label, "namespace": namespace,
                    "role": role, "ticks": ticks, "arms": mine}
        path = out / f"{label}-{role}.json.gz"
        content = lp.write_gz(path, document)
        manifest["files"][role] = {"path": str(path).replace("\\", "/"), "file_sha256": sha256_file(path),
                                   "content_sha256": content,
                                   "outcomes_sha256": {a: digest([{k: r.get(k) for k in ("episode", "status", "cost",
                                                                                         "group_costs", "counts",
                                                                                         "ledger", "metrics")}
                                                                  for r in recs]) for a, recs in mine.items()}}
    write_json(out / f"{label}-manifest.json", manifest)
    return manifest


def horizon_arms(protocol: dict) -> list:
    out = []
    for entry in protocol["families"].values():
        out += [entry["a0"], entry["N"], entry["b0"], entry["M"]]
    return sorted(out)


def command_heldout(args: argparse.Namespace) -> int:
    protocol, protocol_sha = load_protocol(require_commit=not args.allow_uncommitted)
    manifest = run_heldout(protocol, protocol_sha, args.workers, HELDOUT_DIR, CHUNK_DIR)
    print(f"{manifest['runs']} held-out runs, {manifest['failed_runs']} failed, {manifest['wall_s']:.0f} s")
    horizon = run_heldout(protocol, protocol_sha, args.workers, HELDOUT_DIR, CHUNK_DIR, ticks=protocol["horizon"]["ticks"],
                          arms=horizon_arms(protocol), label="horizon")
    print(f"{horizon['runs']} longer-horizon runs, {horizon['failed_runs']} failed, {horizon['wall_s']:.0f} s")
    return 0


def register(commands) -> None:
    for name, handler, text in (("train", command_train, "forced-branch training records of both conditions"),
                                ("select", command_select, "build the families and select on whole episodes"),
                                ("pilot", command_pilot, "run the held-out plan on pilot episodes")):
        parser = commands.add_parser(name, help=text)
        parser.add_argument("--workers", type=int, default=8)
        if name in ("train", "select"):
            parser.add_argument("--roles", nargs="+", default=list(s4.CONDITIONS))
        parser.set_defaults(run=handler)
    parser = commands.add_parser("freeze", help="write the protocol from the committed calibration")
    parser.add_argument("--workers", type=int, default=12)
    parser.set_defaults(run=command_freeze)
    parser = commands.add_parser("heldout", help="run the frozen arms on the held-out episodes, then the longer horizon")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.set_defaults(run=command_heldout)
