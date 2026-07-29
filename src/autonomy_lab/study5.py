"""STUDY-005 command line, calibration half: can a sparse feedback budget beat both silence and full sending?

Stages, in order, and where their evidence goes (``studies/study_005``):

* ``train`` runs, per condition and cell (silent S; quantized Q_p and null N_p on the Bernoulli calendar of each
  budget p), the fixed anchors, keeps the best as the base action, records a uniform draw of eligible decisions and
  forces every alternative there (``calibration/train-<role>.json.gz``).
* ``select`` builds every cell's family without duplicates (anchors, shared pure-history rules, then the cell's own
  rules alternating between the staleness-aware method of ``staleness_model`` and the earlier methods) and scores every
  candidate on whole selection episodes (``calibration/select-<role>.json.gz``).
* ``frequency`` runs the winners of S, Q_1 and the intermediate Q_p on fresh episodes and fixes p† and Q†
  (``calibration/frequency.json``).
* ``study5_run`` holds the pilot, the frozen protocol, the held-out runs and the mechanism runs; ``study5_analysis`` the
  analysis, tables, figures and replays.

Stages that run episodes are tied by the run digest; every cached batch is keyed by the digest of its complete task list
(configuration, scenario key, method with its calendar, namespace, horizon, options) and of the run code, so changing
any one of them never reuses a cache. Every random stream, the sending calendar included, is derived from its
namespace path with SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import multiprocessing
import platform
import random
import time
from fractions import Fraction
from pathlib import Path

from . import contrast_model as cm
from . import ladder_profile as lp
from . import staleness_model as sm
from . import study3 as s3
from .calibration import derive_seed
from .conditional import eligibility, local_view, window_cost
from .enumeration import Action
from .fleet import Method, Policy, make_scenario, rich_features, run_episode
from .study import (BASE, _peak_memory_mb, condition_config, config_from_dict, config_to_dict, digest,
                    method_from_dict, read_json, sha256_file, write_json)

STUDY_DIR = Path("studies") / "study_005"
CALIBRATION_DIR = STUDY_DIR / "calibration"
FREQUENCY_PATH = CALIBRATION_DIR / "frequency.json"
RUNS_DIR = Path("runs") / "study_005"
PROFILE_PATH = s3.PROFILE_PATH
OPPORTUNITY_PATH = s3.OPPORTUNITY_PATH
DELTA_J = s3.DELTA_J
ANALYSIS_ONLY = ("study3_analysis.py", "study3_cli.py", "study4_analysis.py", "study4_cli.py", "study5_analysis.py",
                 "study5_cli.py", "svgplot.py")

CONDITIONS = {"x4": {"load": 0.65, "cpu_scale": 4}, "x8": {"load": 0.65, "cpu_scale": 8}}
BUDGETS = ("0", "1/8", "1/4", "1/2", "3/4", "1")
INTERMEDIATE = ("1/8", "1/4", "1/2", "3/4")
NAMESPACES = {"train": "study005-train", "select": "study005-select", "frequency": "study005-frequency",
              "pilot": "study005-pilot", "dry_run": "study005-dryrun", "heldout": "study005-heldout",
              "mechanism": "study005-mechanism"}
BUDGET = {"train_episodes": 40, "train_decisions": 48, "window": s3.WINDOW, "select_episodes": 60,
          "frequency_episodes": 100, "candidates": {"wide": 48, "intermediate": 12}}
ACTIONS = s3.ACTION_SETS["progressive"]
OLD_GRID = [(30.0, 0.0), (3.0, 0.0), (300.0, 0.0), (30.0, 0.05), (3.0, 0.05), (30.0, 0.15), (3.0, 0.15),
            (300.0, 0.05), (300.0, 0.15), (1000.0, 0.0), (30.0, 0.3), (3.0, 0.3), (1000.0, 0.05), (300.0, 0.3),
            (1000.0, 0.15), (1000.0, 0.3)]
NEW_GRID = [(h, m, margin) for margin in (0.0, 0.05, 0.15) for h in (30.0, 3.0, 300.0) for m in (10.0, 100.0, 1000.0)]
MIN_SUPPORT = 25
KIND = {"S": "silent", "N": "uninformative", "Q": "quantized"}
INFO = {"S": "silent", "N": "null", "Q": "quantized"}


def run_digest(directory: Path | None = None) -> str:
    directory = Path(__file__).resolve().parent if directory is None else Path(directory)
    hasher = hashlib.sha256()
    for path in sorted(directory.glob("*.py")):
        if path.name in ANALYSIS_ONLY:
            continue
        hasher.update(path.name.encode("utf-8") + b"\0")
        hasher.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return hasher.hexdigest()


def run_unchanged(value: str) -> None:
    if run_digest() != value:
        raise ValueError("the code that runs episodes changed while the stage was executing; run it again")


def p_value(budget: str) -> float:
    return float(Fraction(budget))


def condition(role: str) -> dict:
    spec = CONDITIONS[role]
    name = s3.condition_name(spec["load"], spec["cpu_scale"])
    entry = read_json(OPPORTUNITY_PATH)["conditions"][name]
    medians, lead = entry["median_service_us"], BASE.feedback_lead_us
    return {"role": role, "name": name, "config": condition_config(BASE, s3.condition_spec(spec["load"], spec["cpu_scale"])),
            "thresholds_us": [lead + medians["refine"], lead + medians["precise"] - medians["coarse"]]}


def cells(budgets=BUDGETS) -> list[str]:
    """S for the silent channel; Q and N for each positive budget."""
    out = ["S"] if "0" in budgets else []
    for b in budgets:
        if b != "0":
            out += [f"Q{b}", f"N{b}"]
    return out


def cell_parts(cell: str) -> tuple[str, str]:
    return cell[0], ("0" if cell == "S" else cell[1:])


def cell_method(cell: str, policy: Policy, thresholds, *, feedback: str | None = None, calendar: str = "bernoulli",
                name: str | None = None) -> dict:
    kind, budget = cell_parts(cell)
    feedback = feedback or KIND[kind]
    broadcast = feedback != "silent"
    return Method(name or cell, True, feedback, policy, tuple(thresholds) if broadcast else (),
                  calendar=(calendar, p_value(budget)) if broadcast else ()).describe()


def quota(cell: str) -> int:
    kind, budget = cell_parts(cell)
    return BUDGET["candidates"]["intermediate" if budget in INTERMEDIATE else "wide"]


# --- running tasks ---------------------------------------------------------------------------------------------------

_PROFILES: dict = {}


def _init(paths: dict) -> None:
    global _PROFILES
    _PROFILES = {name: s3.load_profile(Path(path)) for name, path in paths.items()}


RESULT_FIELDS = ("cost", "group_costs", "metrics", "counts", "ledger", "diagnostics", "feedback_log")


def _run(task: dict) -> dict:
    started = time.perf_counter()
    out = {"key": task["key"]}
    try:
        config = config_from_dict(task["config"])
        scenario = make_scenario(config, task["namespace"], task["condition"], task["episode"])
        forced = {(g, k): Action(a) for g, k, a in task.get("forced", ())}
        result = run_episode(config, scenario, method_from_dict(task["method"]), _PROFILES[task["profile"]],
                             diagnose=task.get("diagnose", False), forced=forced, stop_tick=task.get("stop_tick"),
                             record=task.get("record", False), opportunity=task.get("opportunity"),
                             feedback_log=task.get("feedback_log", False))
        if not math.isfinite(result.cost):
            raise ArithmeticError(f"non-finite cost {result.cost}")
        for name in task["keep"]:
            value = getattr(result, name)
            out[name] = list(value) if name == "group_costs" else value
        if task.get("record"):
            decisions = list(result.decisions)
            if task.get("sample"):
                sample = task["sample"]
                eligible = [d for d in decisions if eligibility(d, config, sample["window"]) is None]
                draw = random.Random(derive_seed(*sample["seed"]))
                decisions = sorted(draw.sample(eligible, min(sample["count"], len(eligible))),
                                   key=lambda d: (d["tick"], d["group"]))
            if task.get("pick"):
                decisions = [d for d in decisions if [d["group"], d["tick"]] == list(task["pick"])]
            out["decisions"] = decisions
            out["stage_costs"] = [list(c) for c in result.stage_costs]
        out["status"] = "ok"
    except Exception as error:  # noqa: BLE001 - kept as a failed record
        out.update(status="failed", error=f"{type(error).__name__}: {error}")
    out["wall_s"] = time.perf_counter() - started
    out["peak_memory_mb"] = _peak_memory_mb()
    return out


def run_pool(tasks: list[dict], workers: int, *, allow_failures: bool = False) -> list[dict]:
    profiles = {"ladder": str(PROFILE_PATH)}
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


def task(key, config: dict, namespace: str, condition_name: str, episode: int, method: dict, **options) -> dict:
    return {"key": key, "config": config, "namespace": namespace, "condition": condition_name, "episode": episode,
            "method": method, "profile": options.pop("profile", "ladder"), "keep": options.pop("keep", ["cost"]),
            **options}


def cache_key(tasks: list[dict], source: str, extra: object = None) -> str:
    """Everything a cached batch depends on: every task in full and the run code (and a protocol, if any)."""
    return digest({"tasks": tasks, "run_sha256": source, "extra": extra})


def cached_pool(path: Path, tasks: list[dict], workers: int, source: str, *, extra: object = None,
                allow_failures: bool = False) -> list[dict]:
    """Run ``tasks`` once; a saved batch is reused only when its key matches in full."""
    key = cache_key(tasks, source, extra)
    if path.exists():
        saved = lp.read_gz(path)
        if saved.get("cache_key") == key:
            return saved["results"]
    results = run_pool(tasks, workers, allow_failures=allow_failures)
    run_unchanged(source)
    lp.write_gz(path, {"cache_key": key, "results": results})
    return results


def environment() -> dict:
    return {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
            "logical_processors": multiprocessing.cpu_count()}


# --- training --------------------------------------------------------------------------------------------------------

STRIP = ("group", "tick", "sample_us", "dark", "skipped", "bin", "view")


def train_path(role: str) -> Path:
    return CALIBRATION_DIR / f"train-{role}.json.gz"


def select_path(role: str) -> Path:
    return CALIBRATION_DIR / f"select-{role}.json.gz"


def anchor(action: str) -> Policy:
    return Policy("fixed", low=Action(action))


def command_train(args: argparse.Namespace) -> int:
    source, started = run_digest(), time.perf_counter()
    episodes = list(range(BUDGET["train_episodes"]))
    namespace, window = NAMESPACES["train"], BUDGET["window"]
    for role in args.roles:
        c = condition(role)
        config, config_dict = c["config"], config_to_dict(c["config"])
        budgets = budgets_of(role, args)
        document = {"role": role, "condition": c["name"], "thresholds_us": c["thresholds_us"], "budgets": budgets,
                    "namespace": namespace, "episodes": episodes, "budget": BUDGET, "run_sha256": source, "cells": {}}
        runs = 0
        for cell in cells(budgets):
            kind, budget = cell_parts(cell)
            checkpoint = RUNS_DIR / "train" / role
            anchor_tasks = [task(["anchor", cell, a, e], config_dict, namespace, c["name"], e,
                                 cell_method(cell, anchor(a), c["thresholds_us"])) for a in ACTIONS for e in episodes]
            anchors = cached_pool(checkpoint / f"{cell.replace('/', '_')}-anchors.json.gz", anchor_tasks, args.workers,
                                  source)
            costs = {a: [r["cost"] for r in anchors if r["key"][2] == a] for a in ACTIONS}
            means = {a: s3._mean(costs[a]) for a in ACTIONS}
            base = min(ACTIONS, key=lambda a: (means[a], ACTIONS.index(a)))
            base_method = cell_method(cell, anchor(base), c["thresholds_us"])
            base_tasks = [task(["base", cell, e], config_dict, namespace, c["name"], e, base_method, record=True,
                               sample={"seed": [namespace, c["name"], cell, e], "count": BUDGET["train_decisions"],
                                       "window": window}) for e in episodes]
            bases = {r["key"][2]: r for r in cached_pool(checkpoint / f"{cell.replace('/', '_')}-bases.json.gz",
                                                         base_tasks, args.workers, source)}
            branch_tasks = [task(["branch", cell, e, d["group"], d["tick"], alt], config_dict, namespace, c["name"], e,
                                 base_method, record=True, forced=[[d["group"], d["tick"], alt]],
                                 stop_tick=d["tick"] + window + 1, pick=[d["group"], d["tick"]])
                            for e, run in bases.items() for d in run["decisions"] for alt in ACTIONS if alt != base]
            branches = cached_pool(checkpoint / f"{cell.replace('/', '_')}-branches.json.gz", branch_tasks,
                                   args.workers, source)
            runs += len(anchor_tasks) + len(base_tasks) + len(branch_tasks)
            rows, mismatches = [], 0
            for branch in branches:
                _, _, e, group, tick, alternative = branch["key"]
                original = next(d for d in bases[e]["decisions"] if (d["group"], d["tick"]) == (group, tick))
                forced = branch["decisions"][0]
                same = (forced["view"] == original["view"] and forced["history"] == original["history"]
                        and forced["action"] == alternative and forced["forced"])
                mismatches += not same
                rows.append({"episode": e, "group": group, "tick": tick, "alternative": alternative,
                             "key": s3.decision_key(original, INFO[kind]),
                             "D": window_cost(branch["stage_costs"], config.warmup_ticks, tick, window)
                             - window_cost(bases[e]["stage_costs"], config.warmup_ticks, tick, window)})
            if mismatches:
                raise RuntimeError(f"{role} {cell}: {mismatches} branches did not share their baseline's prefix")
            decisions = [{"episode": e, **{k: d[k] for k in STRIP if k in d}}
                         for e, run in sorted(bases.items()) for d in run["decisions"]]
            document["cells"][cell] = {"anchor_costs": costs, "anchor_means": means, "base": base,
                                       "decisions": decisions, "rows": rows,
                                       "ranking": s3.rank_cell(f"progressive-{INFO[kind]}", base, rows)}
            print(f"{role} {cell:6s} base {base:11s} {len(rows)} branches, {time.perf_counter() - started:.0f} s",
                  flush=True)
        run_unchanged(source)
        document.update(runs=runs, wall_s=time.perf_counter() - started, workers=args.workers)
        content = lp.write_gz(train_path(role), document)
        print(f"trained {role}: {runs} runs -> {train_path(role)} (content sha256 {content[:16]})", flush=True)
    return 0


def budgets_of(role: str, args: argparse.Namespace) -> list[str]:
    """Every budget at the main condition; at x8 (descriptive) the silent channel, p† and full sending."""
    if role == "x4":
        return list(BUDGETS)
    frequency = read_json(FREQUENCY_PATH)
    return ["0", frequency["p_dagger"], "1"]


# --- families --------------------------------------------------------------------------------------------------------


def views_of(train: dict) -> list:
    return [local_view(d) for cell in train["cells"] for d in train["cells"][cell]["decisions"]]


def signature(method: dict, views: list) -> tuple:
    m = method_from_dict(method)
    return tuple(m.policy.decide(v, True).value for v in views)


def specs(train: dict) -> dict:
    values: dict = {}
    for view in views_of(train):
        for name, value in rich_features(view).items():
            values.setdefault(name, []).append(value)
    return {name: cm.feature_spec(values, timing=name != "history", symbol=name == "symbol")
            for name in ("history", "timing", "symbol")}


def contrast_rows(train: dict, cell: str) -> list[dict]:
    decisions = {(d["episode"], d["group"], d["tick"]): d for d in train["cells"][cell]["decisions"]}
    return [{"view": local_view(decisions[(r["episode"], r["group"], r["tick"])]), "alternative": r["alternative"],
             "D": r["D"]} for r in train["cells"][cell]["rows"]]


def nested(ranking: list, k: int) -> list:
    return [[item["key"], item["alternative"]] for item in ranking[:k]]


OLD_SPEC = {"S": "history", "N": "timing", "Q": "symbol"}


def build_families(train: dict) -> dict:
    """Every cell's candidates in order, without two of the same behaviour on the training views.

    Anchors; four rules shared by every cell, the first two nested tables of the silent ranking and the STUDY-004
    regression on the silent records at its first two grid points, all pure history; then the cell's own rules in a
    fixed rotation: for a broadcast cell the staleness-aware method, the STUDY-004 regression, the staleness-aware
    method again and the next deeper ranking table, so that the new method and the earlier ones have equal quotas; for
    the silent cell the regression and the tables only. A candidate acting like an earlier one on every training view
    is logged and not counted."""
    thresholds = train["thresholds_us"]
    feature_specs = specs(train)
    views = views_of(train)
    fits: dict = {}
    s_base = train["cells"]["S"]["base"]

    def alternatives(base):
        return [a for a in ACTIONS if a != base]

    def old_fit(cell, spec, penalty):
        key = ("old", cell, spec, penalty)
        if key not in fits:
            base = train["cells"][cell]["base"]
            fits[key] = cm.fit_contrasts(contrast_rows(train, cell), feature_specs[spec], alternatives(base), penalty)
        return fits[key]

    def new_fit(cell, h, m):
        key = ("new", cell, h, m)
        if key not in fits:
            base = train["cells"][cell]["base"]
            fits[key] = sm.fit(contrast_rows(train, cell), feature_specs["history"], alternatives(base), h, m,
                               MIN_SUPPORT)
        return fits[key]

    shared = []
    for k in (1, 2):
        if k <= len(train["cells"]["S"]["ranking"]):
            shared.append(("shared_old", {"source": "S", "k": k, "base": s_base,
                                          "actions": nested(train["cells"]["S"]["ranking"], k)}))
    for penalty, margin in OLD_GRID[:2]:
        shared.append(("shared_regression", {"source": "S", "penalty": penalty, "margin": margin, "base": s_base}))

    families = {}
    for cell in train["cells"]:
        kind, budget = cell_parts(cell)
        base = train["cells"][cell]["base"]
        entries, log, signatures = [], [], {}
        target = quota(cell)

        def offer(entry: dict, policy: Policy) -> None:
            if len(entries) >= target:
                return
            method = cell_method(cell, policy, thresholds)
            sig = signature(method, views)
            if sig in signatures:
                log.append({**{k: v for k, v in entry.items() if k != "actions"}, "duplicate_of": signatures[sig]})
                return
            signatures[sig] = len(entries)
            entries.append({"index": len(entries), **entry, "method": method, "method_name": "new"
                            if entry["kind"] == "own_new" else ("anchor" if entry["kind"] == "anchor" else "old")})

        for a in ACTIONS:
            offer({"kind": "anchor", "action": a}, anchor(a))
        for name, rule in shared:
            if name == "shared_old":
                offer({"kind": name, **rule}, s3.table_policy("silent", rule["base"], rule["actions"]))
            else:
                offer({"kind": name, **rule}, cm.rule(rule["base"], old_fit("S", "history", rule["penalty"]),
                                                      feature_specs["history"], rule["margin"]))
        new_points = iter(NEW_GRID if kind != "S" else [])
        old_points = iter(OLD_GRID)
        tables = iter(range(1, len(train["cells"][cell]["ranking"]) + 1))
        rotation = ["new", "regression", "new", "table"] if kind != "S" else ["regression", "table"]
        exhausted, turn = set(), 0
        while len(entries) < target and len(exhausted) < len(set(rotation)):
            source = rotation[turn % len(rotation)]
            turn += 1
            if source in exhausted:
                continue
            if source == "new":
                point = next(new_points, None)
                if point is None:
                    exhausted.add(source)
                    continue
                h, m, margin = point
                offer({"kind": "own_new", "penalty": h, "message_penalty": m, "margin": margin, "base": base},
                      sm.rule(base, new_fit(cell, h, m), feature_specs["history"], margin))
            elif source == "regression":
                point = next(old_points, None)
                if point is None:
                    exhausted.add(source)
                    continue
                penalty, margin = point
                spec = OLD_SPEC[kind]
                offer({"kind": "own_regression", "penalty": penalty, "margin": margin, "base": base, "spec": spec},
                      cm.rule(base, old_fit(cell, spec, penalty), feature_specs[spec], margin))
            else:
                k = next(tables, None)
                if k is None:
                    exhausted.add(source)
                    continue
                table = nested(train["cells"][cell]["ranking"], k)
                offer({"kind": "own_table", "k": k, "base": base, "actions": table},
                      s3.table_policy(INFO[kind], base, table))
        families[cell] = {"candidates": entries, "duplicates": log, "distinct": len(entries), "quota": target}
    summary = {}
    for key, value in sorted(fits.items(), key=lambda kv: repr(kv[0])):
        method, cell = key[0], key[1]
        if method == "old":
            summary["|".join(map(str, key))] = {a: {k: f[k] for k in ("intercept", "records", "tokens", "residual_sd")}
                                                for a, f in value.items()}
        else:
            summary["|".join(map(str, key))] = {a: {"message": f["message"], "support": f["support"]}
                                                for a, f in value.items()}
    return {"families": families, "specs": {k: {"history_cuts": [[n, list(c)] for n, c in v["history_cuts"]],
                                                "split": v["split"], "interactions": list(v["interactions"])}
                                            for k, v in feature_specs.items()}, "fits": summary}


# --- selection --------------------------------------------------------------------------------------------------------


def command_select(args: argparse.Namespace) -> int:
    source, started = run_digest(), time.perf_counter()
    episodes = list(range(BUDGET["select_episodes"]))
    namespace = NAMESPACES["select"]
    for role in args.roles:
        train = lp.read_gz(train_path(role))
        if train["run_sha256"] != source:
            raise SystemExit(f"the code changed since training {role}; train again")
        c = condition(role)
        built = build_families(train)
        config_dict = config_to_dict(c["config"])
        tasks = [task([cell, entry["index"], e], config_dict, namespace, c["name"], e, entry["method"],
                      keep=["cost", "ledger", "counts", "diagnostics", "feedback_log"], diagnose=True,
                      feedback_log=True)
                 for cell, family in built["families"].items() for entry in family["candidates"] for e in episodes]
        runs = {tuple(r["key"]): r for r in cached_pool(RUNS_DIR / "select" / f"{role}.json.gz", tasks, args.workers,
                                                         source)}
        out = {"role": role, "condition": c["name"], "thresholds_us": c["thresholds_us"], "budgets": train["budgets"],
               "namespace": namespace,
               "episodes": episodes, "train_sha256": sha256_file(train_path(role)), "run_sha256": source,
               "specs": built["specs"], "fits": built["fits"], "cells": {}, "runs": len(tasks)}
        for cell, family in built["families"].items():
            for entry in family["candidates"]:
                mine = [runs[(cell, entry["index"], e)] for e in episodes]
                entry["costs"] = [r["cost"] for r in mine]
                entry["mean_J"] = s3._mean(entry["costs"])
                entry["feedback_us"] = s3._mean(r["ledger"]["feedback"] for r in mine)
                entry["message_changed"] = sum(sum(r["feedback_log"]["changed"].values()) for r in mine)
            candidates = family["candidates"]
            selected = min(candidates, key=lambda x: (x["mean_J"], x["index"]))
            best = {name: min((x for x in candidates if x["method_name"] in (name, "anchor") or x["kind"].startswith("shared")),
                              key=lambda x: (x["mean_J"], x["index"]))["index"] for name in ("new", "old")}
            out["cells"][cell] = {**family, "selected": selected["index"], "best_new": best["new"],
                                  "best_old": best["old"], "base": train["cells"][cell]["base"]}
            print(f"{role} {cell:6s} {family['distinct']:2d}/{family['quota']} distinct, selected "
                  f"{selected['index']:2d} ({selected['kind']}) J {selected['mean_J']:.5f}", flush=True)
        run_unchanged(source)
        out["wall_s"] = time.perf_counter() - started
        content = lp.write_gz(select_path(role), out)
        print(f"selected {role} -> {select_path(role)} (content sha256 {content[:16]})", flush=True)
    return 0


# --- choosing p† -------------------------------------------------------------------------------------------------------


def winner(select: dict, cell: str) -> dict:
    entry = select["cells"][cell]
    return entry["candidates"][entry["selected"]]


def command_frequency(args: argparse.Namespace) -> int:
    """S, Q_1 and the four intermediate Q_p winners on fresh episodes; p† maximises the smaller mean advantage."""
    source, started = run_digest(), time.perf_counter()
    select = lp.read_gz(select_path("x4"))
    if select["run_sha256"] != source:
        raise SystemExit("the code changed since selection")
    c = condition("x4")
    config_dict = config_to_dict(c["config"])
    episodes = list(range(BUDGET["frequency_episodes"]))
    arms = {"S": winner(select, "S")["method"], "Q1": winner(select, "Q1")["method"]}
    arms.update({f"Q{b}": winner(select, f"Q{b}")["method"] for b in INTERMEDIATE})
    tasks = [task([arm, e], config_dict, NAMESPACES["frequency"], c["name"], e, method, keep=["cost", "ledger"])
             for arm, method in arms.items() for e in episodes]
    runs = cached_pool(RUNS_DIR / "frequency.json.gz", tasks, args.workers, source)
    costs = {arm: [r["cost"] for r in runs if r["key"][0] == arm] for arm in arms}
    mean = lambda values: s3._mean(values)
    scores = {}
    for b in INTERMEDIATE:
        q = costs[f"Q{b}"]
        versus_s = mean([s - x for s, x in zip(costs["S"], q)])
        versus_full = mean([f - x for f, x in zip(costs["Q1"], q)])
        scores[b] = {"S - Qp": versus_s, "Q1 - Qp": versus_full, "smaller": min(versus_s, versus_full),
                     "feedback_us": mean([r["ledger"]["feedback"] for r in runs if r["key"][0] == f"Q{b}"])}
    p_dagger = max(INTERMEDIATE, key=lambda b: (scores[b]["smaller"], -p_value(b)))
    run_unchanged(source)
    document = {"namespace": NAMESPACES["frequency"], "episodes": episodes, "run_sha256": source,
                "select_sha256": sha256_file(select_path("x4")), "arms": {a: m["name"] for a, m in arms.items()},
                "means": {arm: mean(v) for arm, v in costs.items()}, "scores": scores, "p_dagger": p_dagger,
                "rule": "p† maximises min(mean(J_S - J_Qp), mean(J_Q1 - J_Qp)) over the intermediate budgets; ties go to "
                        "the smaller p", "wall_s": time.perf_counter() - started, "runs": len(tasks)}
    write_json(FREQUENCY_PATH, document)
    for b in INTERMEDIATE:
        print(f"p = {b:4s} S - Qp {scores[b]['S - Qp']:+.5f}, Q1 - Qp {scores[b]['Q1 - Qp']:+.5f}")
    print(f"p† = {p_dagger} -> {FREQUENCY_PATH}")
    return 0


def register(commands) -> None:
    for name, handler, text in (("train", command_train, "forced-branch training of every cell"),
                                ("select", command_select, "families and whole-episode selection"),
                                ("frequency", command_frequency, "fix p† on fresh episodes")):
        parser = commands.add_parser(name, help=text)
        parser.add_argument("--workers", type=int, default=8)
        if name != "frequency":
            parser.add_argument("--roles", nargs="+", default=["x4"])
        parser.set_defaults(run=handler)
