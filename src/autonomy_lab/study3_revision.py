"""STUDY-003 revision after the review of 2026-12-13 (decision 0006): shared history candidates, the constant-symbol
diagnostic M and a supplementary freeze with its own held-out episodes.

The original freeze (``a82f911``), its held-out records and its results stay as they are. The supplementary study
keeps the working point, the main condition, the timing, the legal information, the cost and the three primary
comparisons. It reuses the verified sensing, profile, opportunity statistics and ranking, and tunes, pilots,
freezes and runs in its own namespaces:

* ``rev-rank-check`` reruns rank episode 0 of every cell with this code (the anchors, the recorded base and its
  forced branches) and compares every cost and D with the committed ranking, which is reused only if all match.
* ``rev-tune`` gives the four cells of an action set the same fixed anchors and the same six pure-history tables:
  the nested tables of the null and silent rankings, alternately from k = 1, without duplicates. Each cell fills
  its remaining slots up to 18 candidates: the silent and null cells with deeper history tables of their own
  ranking, the quantized and free cells with tables that also read the delivered symbol. Constructed views show,
  for every candidate, a history change and a symbol change that alter its action, where it has them.
* ``rev-pilot`` runs every cell's selected rule, the constant-symbol arm M of each action set (the quantized cell's
  selected rule on the unchanged quantized broadcast, with the constant 0 delivered) and the two references on
  fresh episodes, and fixes the held-out sample size by the original rule.
* ``rev-freeze`` writes ``revision/protocol.json``; ``rev-heldout`` runs it once it is committed.

Per action set, with S, N, Q and M the silent, null, quantized and constant-symbol arms,
V = S - Q = (S - N) + (N - M) + (M - Q): occupancy and selection response, two rules under the same constant
input, and the selected quantized rule's closed-loop use of the symbol. N - Q keeps the original equal-occupancy
comparison of independently selected rules.
"""

from __future__ import annotations

import argparse
import copy
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import ladder_profile as lp
from . import study3 as s3
from .enumeration import Action
from .fleet import LocalView, Policy
from .study import config_to_dict, read_json, sha256_file, source_digest, write_json

REVISION_DIR = s3.STUDY_DIR / "revision"
RANK_CHECK_PATH = REVISION_DIR / "rank_check.json"
TUNING_PATH = REVISION_DIR / "tuning.json.gz"
PILOT_PATH = REVISION_DIR / "pilot.json.gz"
PROTOCOL_PATH = REVISION_DIR / "protocol.json"
HELDOUT_DIR = REVISION_DIR / "heldout"
NAMESPACES = {"tune": "study003-rev-tune", "pilot": "study003-rev-pilot", "dry_run": "study003-rev-dryrun",
              "heldout": "study003-rev-heldout"}
BUDGET = {"candidates": 18, "shared_history": 6, "tune_episodes": 60, "pilot_episodes": 64, "dry_run_episodes": 6,
          "rank_check_episodes": [0]}
TUNED = list(s3.CELLS)
CONSTANT = {actions: f"{actions}-constant" for actions in s3.ACTION_SETS}
REFERENCES = {"always_precise": {"cell": "exclusive-silent", "action": "precise"},
              "always_progressive": {"cell": "progressive-silent", "action": "progressive"}}
ARMS = [arm for actions in s3.ACTION_SETS
        for arm in [f"{actions}-{info}" for info in s3.INFOS] + [CONSTANT[actions]]] + list(REFERENCES)
H3_REFERENCE_ARM = "always_progressive"
USE_ARMS = ["progressive-silent", "progressive-quantized"]

# Paired episode contrasts J(first) - J(second), positive favouring the second; a contrast may also be the
# difference of two contrasts defined before it.
PRIMARY = [["V_exclusive", "exclusive-silent", "exclusive-quantized"],
           ["V_progressive", "progressive-silent", "progressive-quantized"],
           ["I", "V_exclusive", "V_progressive"]]
SECONDARY = []
for _actions in s3.ACTION_SETS:
    _s, _n, _q, _f, _m = (f"{_actions}-silent", f"{_actions}-null", f"{_actions}-quantized", f"{_actions}-free",
                          CONSTANT[_actions])
    SECONDARY += [[f"occupancy_response_{_actions}", _s, _n], [f"rule_under_constant_{_actions}", _n, _m],
                  [f"content_fixed_rule_{_actions}", _m, _q], [f"content_independent_{_actions}", _n, _q],
                  [f"free_value_{_actions}", _s, _f]]
SECONDARY += [["refinement_silent", "exclusive-silent", "progressive-silent"],
              ["refinement_quantized", "exclusive-quantized", "progressive-quantized"],
              ["silent_rule_vs_always_precise", "always_precise", "exclusive-silent"],
              ["progressive_rule_vs_always_progressive", "always_progressive", "progressive-silent"]]
DECOMPOSITIONS = {actions: {"total": f"V_{actions}",
                            "terms": [f"occupancy_response_{actions}", f"rule_under_constant_{actions}",
                                      f"content_fixed_rule_{actions}"]} for actions in s3.ACTION_SETS}


def contrast_series(definitions: list, costs: dict, episodes: list) -> dict:
    """Every contrast's paired values over ``episodes``, in definition order."""
    out: dict = {}
    for name, first, second in definitions:
        a = out[first] if first in out else [costs[first][e] for e in episodes]
        b = out[second] if second in out else [costs[second][e] for e in episodes]
        out[name] = [x - y for x, y in zip(a, b)]
    return out


# --- the shared candidates -------------------------------------------------------------------------------------


def _signature(actions) -> tuple:
    return tuple(sorted(tuple(pair) for pair in actions))


def _nested(ranking: list, k: int) -> list:
    return [[item["key"], item["alternative"]] for item in ranking[:k]]


def shared_history(rank: dict, actions: str) -> list[dict]:
    """The pure-history tables every cell of an action set shares: nested tables of the null and the silent
    rankings, alternately from k = 1, without duplicates, until there are ``shared_history`` of them."""
    null, silent = rank["cells"][f"{actions}-null"], rank["cells"][f"{actions}-silent"]
    if null["base"] != silent["base"]:
        raise ValueError(f"{actions}: the null and silent rankings start from different base actions")
    chosen, seen = [], set()
    depth = max(len(null["ranking"]), len(silent["ranking"]))
    for k in range(1, depth + 1):
        for source, ranked in (("null", null), ("silent", silent)):
            if k > len(ranked["ranking"]):
                continue
            table = _nested(ranked["ranking"], k)
            if _signature(table) in seen:
                continue
            seen.add(_signature(table))
            chosen.append({"source": source, "k": k, "base": null["base"], "actions": table})
            if len(chosen) == BUDGET["shared_history"]:
                return chosen
    return chosen


def own_rules(rank: dict, cell: str, count: int, exclude: set) -> list[dict]:
    """A cell's own exploration: deeper history tables of its own ranking (silent and null), or tables over the
    history and the delivered symbol (quantized and free), nested from k = 1; past the ranking the full table
    repeats, so every cell evaluates the same number of candidates."""
    actions, info = s3.cell_parts(cell)
    ranked = rank["cells"][cell]
    tables = []
    for k in range(1, len(ranked["ranking"]) + 1):
        table = _nested(ranked["ranking"], k)
        if s3.INFOS[info]["split"] != "symbol" and _signature(table) in exclude:
            continue
        tables.append({"source": cell.split("-", 1)[1], "k": k, "base": ranked["base"], "actions": table})
        if len(tables) == count:
            break
    while tables and len(tables) < count:
        tables.append(dict(tables[-1]))
    return tables


def table_rule(split: str, base: str, actions) -> Policy:
    return Policy("action_table", high=Action(base), split=split, history_cuts=s3._cuts(),
                  actions=tuple((key, action) for key, action in actions))


def family(cell: str, rank: dict, thresholds) -> list[dict]:
    actions, info = s3.cell_parts(cell)
    entries = [{"index": i, "kind": "anchor", "action": a,
                "method": s3.cell_method(cell, s3.anchor_policy(a), thresholds)}
               for i, a in enumerate(s3.ACTION_SETS[actions])]
    shared = shared_history(rank, actions)
    for rule in shared:
        entries.append({"index": len(entries), "kind": "shared_history", **rule,
                        "method": s3.cell_method(cell, table_rule("", rule["base"], rule["actions"]), thresholds)})
    kind = "own_symbol" if s3.INFOS[info]["split"] == "symbol" else "own_history"
    for rule in own_rules(rank, cell, BUDGET["candidates"] - len(entries), {_signature(r["actions"]) for r in shared}):
        policy = table_rule(s3.INFOS[info]["split"], rule["base"], rule["actions"])
        entries.append({"index": len(entries), "kind": kind, **rule,
                        "method": s3.cell_method(cell, policy, thresholds)})
    return entries


# --- what a candidate can react to, shown on constructed views -------------------------------------------------

DELAYS = {(1, 1): (1000,) * 8, (1, 0): (2000,) * 7 + (248,), (0, 1): (248,) * 7 + (400,), (0, 0): (248,) * 8}
NOW_US = 100_000


def view_for(part: str, symbol: int | None) -> LocalView:
    """A legal view whose history key is ``part`` (group and the four history classes), with ``symbol``
    delivered 1 ms before the decision, or none."""
    fields = dict(item.split(":") for item in part.split("|")[1:])
    group = int(part.split("|")[0][1:])
    smoothed, last = int(fields["smoothed_delay_us"]), int(fields["last_delay_us"])
    since_ack = 5000 if int(fields["since_ack_us"]) else 1000
    feedback = None if symbol is None else (symbol, NOW_US - 1000, NOW_US - 900)
    view = LocalView(NOW_US, False, DELAYS[(smoothed, last)], feedback, 0, None, group, "", NOW_US - 2000,
                     NOW_US - since_ack, bool(int(fields["outstanding"])), False, False)
    probe = table_rule("", "precise", ())
    if probe.table_key(view) != part:
        raise AssertionError(f"constructed view reads {probe.table_key(view)}, not {part}")
    return view


def _describe_view(view: LocalView) -> dict:
    return {"group": view.group, "grant_delays_us": list(view.grant_delays_us), "outstanding": view.outstanding,
            "since_ack_us": view.now_us - view.last_ack_us, "feedback": view.feedback}


def history_parts(groups: int) -> list[str]:
    parts = [f"g{g}" for g in range(groups)]
    for name, cuts in s3.HISTORY_CUTS:
        parts = [f"{p}|{name}:{c}" for p in parts for c in range(len(cuts) + 1)]
    return parts


def capability(cell: str, entry: dict, groups: int) -> dict:
    """Pairs of constructed views on which the deployed rule takes different actions: two histories with the same
    symbol, and, for cells that deliver one, two symbols with the same history. A rule that ever takes the
    progressive action reacts to refinement readiness, which the same-prefix replay shows on the air."""
    actions, info = s3.cell_parts(cell)
    method = s3.method_from_dict(entry["method"])
    progressive = method.progressive
    symbols = [0, 1, 2] if s3.INFOS[info]["split"] == "symbol" or info == "free" else [None]
    decide = lambda part, s: method.policy.decide(view_for(part, s), progressive).value
    parts = history_parts(groups)
    history_example = symbol_example = None
    for s in symbols:
        taken = {part: decide(part, s) for part in parts}
        if len(set(taken.values())) > 1:
            a = parts[0]
            b = next(p for p in parts if taken[p] != taken[a])
            history_example = {"views": [_describe_view(view_for(a, s)), _describe_view(view_for(b, s))],
                               "keys": [a, b], "actions": [taken[a], taken[b]]}
            break
    if symbols != [None]:
        for part in parts:
            taken = {s: decide(part, s) for s in symbols}
            if len(set(taken.values())) > 1:
                s1 = symbols[0]
                s2 = next(s for s in symbols if taken[s] != taken[s1])
                symbol_example = {"views": [_describe_view(view_for(part, s1)), _describe_view(view_for(part, s2))],
                                  "key": part, "actions": [taken[s1], taken[s2]]}
                break
    used = {entry.get("action")} if entry["kind"] == "anchor" else ({a for _, a in entry["actions"]} | {entry["base"]})
    return {"history": history_example is not None, "symbol": symbol_example is not None,
            "readiness": "progressive" in used, "history_example": history_example, "symbol_example": symbol_example}


# --- reusing the ranking -----------------------------------------------------------------------------------------


def command_rank_check(args: argparse.Namespace) -> int:
    """Rank episode 0 of every cell rerun with this code: anchors, the recorded base and its forced branches."""
    started = time.perf_counter()
    rank = lp.read_gz(s3.RANK_PATH)
    main = s3.main_condition()
    config = main["config"]
    config_dict, namespace = config_to_dict(config), rank["namespace"]
    episodes = BUDGET["rank_check_episodes"]
    anchor_tasks, base_tasks = [], []
    for cell in TUNED:
        actions = s3.ACTION_SETS[s3.cell_parts(cell)[0]]
        for action in actions:
            for e in episodes:
                anchor_tasks.append(s3._task(["anchor", cell, action, e], config_dict, namespace, main["name"], e,
                                             s3.cell_method(cell, s3.anchor_policy(action), main["thresholds_us"])))
        base = rank["cells"][cell]["base"]
        for e in episodes:
            base_tasks.append(s3._task(["base", cell, e], config_dict, namespace, main["name"], e,
                                       s3.cell_method(cell, s3.anchor_policy(base), main["thresholds_us"]),
                                       record=True, sample={"seed": [namespace, "rank", cell, e],
                                                            "count": rank["budget"]["rank_decisions"],
                                                            "window": rank["window"]}))
    anchors = s3.run_pool(anchor_tasks, args.workers, {"ladder": str(s3.PROFILE_PATH)})
    bases = {(r["key"][1], r["key"][2]): r for r in s3.run_pool(base_tasks, args.workers, {"ladder": str(s3.PROFILE_PATH)})}
    branch_tasks = []
    for (cell, e), run in bases.items():
        base = rank["cells"][cell]["base"]
        method = s3.cell_method(cell, s3.anchor_policy(base), main["thresholds_us"])
        for d in run["decisions"]:
            for alternative in (a for a in s3.ACTION_SETS[s3.cell_parts(cell)[0]] if a != base):
                branch_tasks.append(s3._task(["branch", cell, e, d["group"], d["tick"], alternative], config_dict,
                                             namespace, main["name"], e, method, record=True,
                                             forced=[[d["group"], d["tick"], alternative]],
                                             stop_tick=d["tick"] + rank["window"] + 1, pick=[d["group"], d["tick"]]))
    branches = s3.run_pool(branch_tasks, args.workers, {"ladder": str(s3.PROFILE_PATH)})
    differences, compared = [], {"anchor_costs": 0, "base_costs": 0, "branches": 0}
    for r in anchors:
        _, cell, action, e = r["key"]
        compared["anchor_costs"] += 1
        if r["cost"] != rank["cells"][cell]["anchor_costs"][action][e]:
            differences.append(["anchor", cell, action, e])
    for (cell, e), run in bases.items():
        compared["base_costs"] += 1
        if run["cost"] != rank["cells"][cell]["base_costs"][e]:
            differences.append(["base", cell, e])
    stored = {(cell, row["episode"], row["group"], row["tick"], row["alternative"]): row["D"]
              for cell in TUNED for row in rank["cells"][cell]["rows"] if row["episode"] in episodes}
    found = set()
    for branch in branches:
        _, cell, e, group, tick, alternative = branch["key"]
        base_run = bases[(cell, e)]
        d = (s3.window_cost(branch["stage_costs"], config.warmup_ticks, tick, rank["window"])
             - s3.window_cost(base_run["stage_costs"], config.warmup_ticks, tick, rank["window"]))
        key = (cell, e, group, tick, alternative)
        found.add(key)
        compared["branches"] += 1
        if stored.get(key) != d:
            differences.append(["branch", *key])
    missing = sorted(set(stored) - found)
    document = {"rank_sha256": sha256_file(s3.RANK_PATH), "run_sha256": s3.run_digest(),
                "rank_run_sha256": rank["source_sha256"], "episodes": episodes, "compared": compared,
                "missing_branches": [list(k) for k in missing], "differences": differences,
                "identical": not differences and not missing, "wall_s": time.perf_counter() - started,
                "workers": args.workers}
    write_json(Path(args.out), document)
    print(f"rank check: {compared} identical {document['identical']} -> {args.out}")
    return 0 if document["identical"] else 1


# --- tuning ------------------------------------------------------------------------------------------------------


def command_tune(args: argparse.Namespace) -> int:
    source, started = s3.run_digest(), time.perf_counter()
    check = read_json(RANK_CHECK_PATH)
    if not check["identical"] or check["rank_sha256"] != sha256_file(s3.RANK_PATH):
        raise SystemExit("the ranking has not been checked against this code; run rev-rank-check first")
    rank = lp.read_gz(s3.RANK_PATH)
    main = s3.main_condition()
    config_dict, namespace = config_to_dict(main["config"]), NAMESPACES["tune"]
    episodes = list(range(BUDGET["tune_episodes"]))
    families = {cell: family(cell, rank, main["thresholds_us"]) for cell in TUNED}
    for actions in s3.ACTION_SETS:
        shared = [[e["actions"] for e in families[f"{actions}-{info}"] if e["kind"] == "shared_history"]
                  for info in s3.INFOS]
        if any(s != shared[0] for s in shared):
            raise RuntimeError(f"{actions}: the cells do not share the same history tables")
    tasks = [s3._task([cell, entry["index"], e], config_dict, namespace, main["name"], e, entry["method"],
                      keep=["cost", "ledger", "counts", "diagnostics"], diagnose=True)
             for cell in TUNED for entry in families[cell] for e in episodes]
    runs = {tuple(r["key"]): r for r in s3.run_pool(tasks, args.workers, {"ladder": str(s3.PROFILE_PATH)})}
    s3.run_unchanged(source)
    document = {"condition": {k: v for k, v in main.items() if k != "config"}, "namespace": namespace,
                "episodes": episodes, "budget": BUDGET, "history_cuts": s3.HISTORY_CUTS, "infos": s3.INFOS,
                "action_sets": s3.ACTION_SETS, "source_sha256": source, "rank_sha256": sha256_file(s3.RANK_PATH),
                "rank_check_sha256": sha256_file(RANK_CHECK_PATH), "cells": {}}
    for cell in TUNED:
        entries = families[cell]
        for entry in entries:
            mine = [runs[(cell, entry["index"], e)] for e in episodes]
            entry["costs"] = [r["cost"] for r in mine]
            entry["mean_J"] = s3._mean(entry["costs"])
            entry["capability"] = capability(cell, entry, main["config"].groups)
            counts: dict = {}
            for r in mine:
                for key, value in r["diagnostics"]["counts"].items():
                    if key.startswith(("frames|", "message_changed|", "sent|")):
                        counts[key] = counts.get(key, 0) + value
            entry["triggered"] = counts
        selected = min(entries, key=lambda x: (x["mean_J"], x["index"]))
        kinds: dict = {}
        for entry in entries:
            kinds[entry["kind"]] = kinds.get(entry["kind"], 0) + 1
        document["cells"][cell] = {
            "candidates": entries, "selected": selected["index"], "rule_counts": kinds,
            "evaluations": len(entries) * len(episodes),
            "family_capability": {k: any(e["capability"][k] for e in entries) for k in ("history", "symbol", "readiness")}}
        print(f"{cell:24s} selected {selected['index']:2d} ({selected['kind']}) mean J {selected['mean_J']:.6f}; "
              f"always precise {entries[0]['mean_J']:.6f}", flush=True)
    document.update(runs=len(tasks), wall_s=time.perf_counter() - started, workers=args.workers)
    content = lp.write_gz(Path(args.out), document)
    print(f"tuned {len(tasks)} runs in {document['wall_s']:.0f} s -> {args.out} (content sha256 {content[:16]})")
    return 0


# --- arms, the pilot and the protocol ------------------------------------------------------------------------


def ignores_symbol(method: dict) -> bool:
    policy = method["policy"]
    return policy["kind"] == "fixed" or (policy["kind"] in ("action_table", "history_table") and policy["split"] == "")


def arm_specs(tuning: dict, main: dict) -> dict:
    arms = {}
    for cell in TUNED:
        entry = tuning["cells"][cell]
        chosen = entry["candidates"][entry["selected"]]
        arms[cell] = {"method": chosen["method"], "profile": "ladder", "candidate": entry["selected"],
                      "kind": chosen["kind"]}
    for actions, name in CONSTANT.items():
        method = copy.deepcopy(arms[f"{actions}-quantized"]["method"])
        method.update(name=name, feedback="constant")
        arms[name] = {"method": method, "profile": "ladder", "candidate": None,
                      "kind": "the quantized cell's selected rule with the constant 0 delivered"}
    for name, spec in REFERENCES.items():
        method = s3.cell_method(spec["cell"], s3.anchor_policy(spec["action"]), main["thresholds_us"])
        method["name"] = name
        arms[name] = {"method": method, "profile": "ladder", "candidate": None, "kind": "reference"}
    return {arm: arms[arm] for arm in ARMS}


def command_pilot(args: argparse.Namespace) -> int:
    source, started = s3.run_digest(), time.perf_counter()
    tuning = lp.read_gz(Path(args.tuning))
    if tuning["source_sha256"] != source:
        raise SystemExit("the code changed since tuning; tune again before the pilot")
    main = s3.main_condition()
    arms = arm_specs(tuning, main)
    config_dict, namespace = config_to_dict(main["config"]), NAMESPACES["pilot"]
    episodes = list(range(BUDGET["pilot_episodes"]))
    tasks = [s3._task([arm, e], config_dict, namespace, main["name"], e, spec["method"], profile=spec["profile"],
                      keep=["cost", "ledger", "counts", "diagnostics"], diagnose=True)
             for arm, spec in arms.items() for e in episodes]
    runs = s3.run_pool(tasks, args.workers, s3.PROFILES)
    s3.run_unchanged(source)
    costs = {arm: {r["key"][1]: r["cost"] for r in runs if r["key"][0] == arm} for arm in arms}
    values = contrast_series(PRIMARY + SECONDARY, costs, episodes)
    intervals = {name: s3.stats.mean_interval(v, s3.LEVEL).as_dict() for name, v in values.items()}
    size = s3.episodes_needed({name: intervals[name]["sd"] for name, _, _ in PRIMARY})
    document = {"condition": {k: v for k, v in main.items() if k != "config"}, "namespace": namespace,
                "episodes": episodes, "arms": arms, "source_sha256": source,
                "tuning_sha256": sha256_file(Path(args.tuning)), "sample_size_rule": s3.SAMPLE_SIZE,
                "intervals": intervals, "sample_size": size,
                "arm_means": {arm: s3._mean(c.values()) for arm, c in costs.items()},
                "per_run_wall_s": s3._mean(r["wall_s"] for r in runs),
                "peak_worker_memory_mb": max((r["peak_memory_mb"] or 0) for r in runs),
                "runs": [{"arm": r["key"][0], "episode": r["key"][1], "cost": r["cost"], "ledger": r["ledger"],
                          "counts": r["counts"], "diagnostics": r["diagnostics"]} for r in runs],
                "wall_s": time.perf_counter() - started, "workers": args.workers}
    content = lp.write_gz(Path(args.out), document)
    for name, _, _ in PRIMARY:
        entry = intervals[name]
        print(f"{name:14s} mean {entry['mean']:+.6f} sd {entry['sd']:.6f} -> {size['by_contrast'][name]} episodes")
    print(f"held-out episodes {size['episodes']}; pilot {len(runs)} runs in {document['wall_s']:.0f} s "
          f"-> {args.out} (content sha256 {content[:16]})")
    return 0


def input_files() -> dict:
    """Every file the supplementary study reads, by role, with its path and SHA-256."""
    paths = {"plan": s3.PLAN_PATH, "measurement": s3.MEASUREMENT_PATH, "selection": s3.SELECTION_PATH,
             "profile": s3.PROFILE_PATH, "anchor_profile": s3.ANCHOR_PROFILE_PATH, "opportunity": s3.OPPORTUNITY_PATH,
             "rank": s3.RANK_PATH, "rank_check": RANK_CHECK_PATH, "tuning": TUNING_PATH, "pilot": PILOT_PATH,
             "original_protocol": s3.PROTOCOL_PATH}
    return {role: {"path": str(path).replace("\\", "/"), "sha256": sha256_file(path)} for role, path in paths.items()}


DEFINITIONS = dict(s3.DEFINITIONS)
DEFINITIONS.update({
    "question": "decision 0006's supplementary comparison at the original main condition: how does allowing the leader "
                "to refine the same frame while it waits change the net value of paid quantized feedback over the "
                "silent rule, when every cell of an action set can choose the same pure-history rules?",
    "families": "every cell of an action set has 18 candidates evaluated on the same 60 tuning episodes of namespace "
                "study003-rev-tune: the fixed anchors, the six pure-history tables all four cells share (the nested "
                "tables of the null and silent rankings, alternately from k = 1, without duplicates), then the cell's "
                "own deeper history tables (silent, null) or tables over history and the delivered symbol (quantized, "
                "free). The lowest mean J is selected, ties to the lower index. The ranking is the original one, "
                "reused after rank episode 0 of every cell was rerun with this code and matched exactly",
    "constant_arm": "M, per action set: the quantized cell's selected rule on the unchanged quantized broadcast (the "
                    "same opportunities, length, charge and composition), with the constant 0 delivered to the leader "
                    "in place of the symbol; a delivered constant still differs from no broadcast. M is a diagnostic "
                    "and takes no part in selection",
    "decomposition": "per episode V = S - Q = (S - N) + (N - M) + (M - Q): occupancy and selection response, two rules "
                     "under the same constant input, and the selected quantized rule's use of the symbol; checked. "
                     "N - Q keeps the original equal-occupancy comparison of independently selected rules. When the "
                     "selected quantized rule ignores the symbol, M and Q must coincide in every outcome field",
    "H3": "the sign and size of I as in the original protocol. The antecedent is the environment's: the perception "
          "selection found a feasible working point, the opportunity statistics covered the main condition with the "
          "low-increment definition, and the held-out reference arm always_progressive re-measures both the low "
          "increment (its mean refinement service at most a third of always_precise's mean precise service) and the "
          "overlap (its in-time share in [0.25, 0.75]). The actual use of progressive frames by progressive-silent "
          "and progressive-quantized (choices, sends and in-time share, undefined when nothing was sent) explains "
          "the mechanism and screens nothing",
    "H2": "as in the original protocol, judged on V_exclusive with V_progressive second; the antecedent is the "
          "original opportunity ratio",
    "seeds": "every random stream is derived by SHA-256 from namespace, condition, episode and event identity; the "
             "held-out namespace study003-rev-heldout is new and shared by every arm",
})


def build_protocol(tuning: dict, pilot: dict, main: dict, *, workers: int, memory_limit_mb: int,
                   namespace: str = NAMESPACES["heldout"], episodes: int | None = None, commit: str | None = None) -> dict:
    arms = arm_specs(tuning, main)
    n = pilot["sample_size"]["episodes"] if episodes is None else episodes
    files = input_files()
    selection = read_json(s3.SELECTION_PATH)
    identities = [{"arms": [CONSTANT[actions], f"{actions}-quantized"],
                   "applies": ignores_symbol(arms[f"{actions}-quantized"]["method"]),
                   "rule": "M and Q coincide in every outcome field when the selected quantized rule ignores the symbol"}
                  for actions in s3.ACTION_SETS]
    return {
        "study": "STUDY-003", "part": "revision", "schema_version": 1,
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision": "docs/decisions/0006-feedback-comparisons.md", "review": "docs/reviews/STUDY-003-evidence.md",
        "main_condition": {"name": main["name"], "spec": main["spec"], "thresholds_us": main["thresholds_us"],
                           "status": main["status"], "config": config_to_dict(main["config"])},
        "working_point": selection["working_point"],
        "arms": arms, "arm_order": ARMS, "cells": TUNED, "constant_arms": CONSTANT, "references": REFERENCES,
        "h3_reference_arm": H3_REFERENCE_ARM, "use_arms": USE_ARMS,
        "contrasts": {"primary": PRIMARY, "secondary": SECONDARY}, "decompositions": DECOMPOSITIONS,
        "identities": identities,
        "metric": {"name": "J", "delta_J": s3.DELTA_J, "level": s3.LEVEL, "secondary_level": 0.95},
        "sample_size": {"rule": s3.SAMPLE_SIZE, "pilot": pilot["sample_size"], "episodes": n},
        "heldout": {"namespace": namespace, "episodes": [0, n], "diagnose": True},
        "budget": BUDGET, "namespaces": NAMESPACES, "history_cuts": s3.HISTORY_CUTS, "infos": s3.INFOS,
        "action_sets": s3.ACTION_SETS, "definitions": DEFINITIONS,
        "tuning_choices": {cell: {"candidate": tuning["cells"][cell]["selected"],
                                  "kind": tuning["cells"][cell]["candidates"][tuning["cells"][cell]["selected"]]["kind"],
                                  "mean_J": tuning["cells"][cell]["candidates"][tuning["cells"][cell]["selected"]]["mean_J"],
                                  "rule_counts": tuning["cells"][cell]["rule_counts"],
                                  "evaluations": tuning["cells"][cell]["evaluations"],
                                  "family_capability": tuning["cells"][cell]["family_capability"]} for cell in TUNED},
        "input_files": files,
        "inputs": {"run_sha256": s3.run_digest(), "source_sha256": source_digest(), "source_commit": commit,
                   **{f"{role}_sha256": entry["sha256"] for role, entry in files.items()},
                   "profile_version": read_json(s3.PROFILE_PATH)["version"]},
        "resources": {"workers": workers, "memory_limit_mb": memory_limit_mb, "runs": n * len(arms),
                      "pilot_per_run_wall_s": pilot["per_run_wall_s"],
                      "pilot_peak_worker_memory_mb": pilot["peak_worker_memory_mb"],
                      "heldout_wall_estimate_s": n * len(arms) * pilot["per_run_wall_s"] / max(workers, 1)},
        "analysis_entry": ["python -B tools/run_study3.py rev-heldout --workers 8",
                           "python -B tools/run_study3.py analyze",
                           "python -B tools/run_study3.py tables",
                           "python -B tools/run_study3.py figures"],
    }


def command_freeze(args: argparse.Namespace) -> int:
    tuning, pilot = lp.read_gz(TUNING_PATH), lp.read_gz(PILOT_PATH)
    if tuning["source_sha256"] != s3.run_digest() or pilot["source_sha256"] != s3.run_digest():
        raise SystemExit("the code that runs episodes changed since tuning or the pilot")
    if pilot["tuning_sha256"] != sha256_file(TUNING_PATH):
        raise SystemExit("the pilot ran other selected rules than the tuning file holds")
    paths = [Path(entry["path"]) for entry in input_files().values()]
    if not args.allow_uncommitted and (not s3.committed(*paths) or s3.git("status", "--porcelain", "--", "src", "tools")):
        raise SystemExit("commit the code and every input before freezing")
    commit = None if args.allow_uncommitted else s3.git("rev-parse", "HEAD")
    protocol = build_protocol(tuning, pilot, s3.main_condition(), workers=args.workers,
                              memory_limit_mb=args.memory_limit_mb, commit=commit)
    write_json(PROTOCOL_PATH, protocol)
    print(f"revision protocol -> {PROTOCOL_PATH} sha256 {sha256_file(PROTOCOL_PATH)}: {protocol['resources']['runs']} "
          f"runs, about {protocol['resources']['heldout_wall_estimate_s'] / 60:.0f} min at {args.workers} workers")
    return 0


def check_input_files(protocol: dict) -> None:
    for role, entry in protocol["input_files"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"{entry['path']} ({role}) differs from the file the protocol froze")


def load_protocol(require_commit: bool, path: Path = PROTOCOL_PATH) -> tuple[dict, str, dict]:
    protocol = read_json(path)
    commits = {"freeze_commit": None, "head_commit": None}
    if require_commit:
        if s3.git("status", "--porcelain", "--", str(path), "src", "tools"):
            raise ValueError("commit the revision protocol and the code before running held-out episodes")
        commits["freeze_commit"] = s3.git("log", "-n", "1", "--format=%H", "--", str(path))
        if not commits["freeze_commit"]:
            raise ValueError("the revision protocol has never been committed")
        commits["head_commit"] = s3.git("rev-parse", "HEAD")
    if s3.run_digest() != protocol["inputs"]["run_sha256"]:
        raise ValueError("the code that runs episodes differs from the code the revision protocol froze")
    check_input_files(protocol)
    spec = protocol["main_condition"]
    if config_to_dict(s3.condition_config(s3.BASE, spec["spec"])) != spec["config"]:
        raise ValueError("the main condition's configuration differs from the frozen one")
    return protocol, sha256_file(path), commits


def command_heldout(args: argparse.Namespace) -> int:
    protocol, protocol_sha, commits = load_protocol(require_commit=not args.allow_uncommitted)
    out = Path(args.out)
    manifest = s3.run_heldout(protocol, protocol_sha, commits, args.workers, out, run_id=uuid.uuid4().hex)
    print(f"{manifest['runs']} revision held-out runs, {manifest['failed_runs']} failed, in {manifest['wall_s']:.0f} s "
          f"-> {out}")
    return 0


def register(commands) -> None:
    p = commands.add_parser("rev-rank-check", help="rerun rank episode 0 of every cell and compare with the ranking")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(RANK_CHECK_PATH))
    p.set_defaults(run=command_rank_check)
    p = commands.add_parser("rev-tune", help="tune the shared-history families of the supplementary study")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(TUNING_PATH))
    p.set_defaults(run=command_tune)
    p = commands.add_parser("rev-pilot", help="run the supplementary study's arms on pilot episodes")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tuning", default=str(TUNING_PATH))
    p.add_argument("--out", default=str(PILOT_PATH))
    p.set_defaults(run=command_pilot)
    p = commands.add_parser("rev-freeze", help="write the revision protocol; commit it before rev-heldout")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--memory-limit-mb", type=int, default=8192)
    p.add_argument("--allow-uncommitted", action="store_true", help="for tests only: skip the commit check")
    p.set_defaults(run=command_freeze)
    p = commands.add_parser("rev-heldout", help="run the frozen supplementary arms on new held-out episodes")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(HELDOUT_DIR))
    p.add_argument("--allow-uncommitted", action="store_true", help="for tests only: skip the commit check")
    p.set_defaults(run=command_heldout)
