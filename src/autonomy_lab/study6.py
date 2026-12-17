"""STUDY-006 command line, antecedent and calibration: can paid feedback pay its airtime where refinement crowds?

Stages, in order, and where their evidence goes (``studies/study_006``):

* ``antecedent-plan`` writes decision 0010's executable test of H2's antecedent; ``antecedent`` runs its probes at
  processor scales x24, x32 and x40 once the plan is committed, and reads the race ratio, the queue predictability and
  the processor crowding (``antecedent/``). The probes never record the closed-loop cost.
* ``train`` runs, at the main scale x32 and per cell (silent S; quantized Q_p on the Bernoulli calendar of each budget
  p; the free symbol F; later the null broadcast N at p†), the fixed anchors, keeps the best as the base action and
  forces every alternative at a uniform draw of eligible decisions (``calibration/train-<side>.json.gz``).
* ``select`` builds every cell's family without duplicates, as STUDY-005 does, and scores every candidate on whole
  selection episodes (``calibration/select-<side>.json.gz``).
* ``finalists`` scores four finalists of every side on the same fresh episodes: the four best silent rules, the four
  budget winners, the four best free-symbol rules and, after N is calibrated, the four best null rules. It fixes S*,
  p† with Q†, F* and N* (``calibration/finalists-<side>.json``).
* ``study6_run`` holds the pilot, the frozen protocol and the held-out runs; ``study6_analysis`` the analysis.

Stages that run episodes are tied by the run digest; every cached batch is keyed by the digest of its complete task list
and of the run code, so changing any one of them never reuses a cache. Every random stream, the sending calendar
included, is derived from its namespace path with SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import multiprocessing
import platform
import time
from fractions import Fraction
from pathlib import Path

from . import antecedent as ante
from . import contrast_model as cm
from . import ladder_profile as lp
from . import staleness_model as sm
from . import study3 as s3
from . import study4 as s4
from . import study5 as s5
from .calibration import derive_seed
from .conditional import window_cost
from .enumeration import Action
from .fleet import FleetConfig, Method, Policy, make_scenario, run_episode
from .numeric import ordered_sum
from .stats import mean_interval
from .study import (BASE, _peak_memory_mb, condition_config, config_from_dict, config_to_dict, digest,
                    method_from_dict, read_json, sha256_file, write_json)

STUDY_DIR = Path("studies") / "study_006"
ANTECEDENT_DIR = STUDY_DIR / "antecedent"
ANTECEDENT_PLAN_PATH = ANTECEDENT_DIR / "plan.json"
PROBES_PATH = ANTECEDENT_DIR / "probes.json.gz"
PREDICT_PATH = ANTECEDENT_DIR / "predict.json.gz"
ANTECEDENT_PATH = ANTECEDENT_DIR / "antecedent.json"
CALIBRATION_DIR = STUDY_DIR / "calibration"
RUNS_DIR = Path("runs") / "study_006"
PROFILE_PATH = s3.PROFILE_PATH
DELTA_J = s3.DELTA_J
ANALYSIS_ONLY = s5.ANALYSIS_ONLY + ("crowding_reference.py", "study6_analysis.py", "study6_cli.py")

LOAD = 0.65
MAIN = "x32"
SCALES = {"x24": 24, "x32": 32, "x40": 40}
BUDGETS = ("1/8", "1/4", "1/2", "1")
NAMESPACES = {"antecedent": "study006-antecedent", "predict_train": "study006-predict-train",
              "predict_test": "study006-predict-test", "train": "study006-train", "select": "study006-select",
              "finalists": "study006-finalists", "pilot": "study006-pilot", "dry_run": "study006-dryrun",
              "heldout": "study006-heldout"}
BUDGET = {"train_episodes": 40, "train_decisions": 48, "window": s3.WINDOW, "select_episodes": 60,
          "finalist_episodes": 100, "finalists": 4, "candidates": {"S": 96, "other": 24}}
ACTIONS = s3.ACTION_SETS["progressive"]
KIND = {"S": "silent", "N": "uninformative", "Q": "quantized", "F": "free"}
INFO = {"S": "silent", "N": "null", "Q": "quantized", "F": "free"}
OLD_SPEC = {"S": "history", "N": "timing", "Q": "symbol", "F": "symbol"}
MAIN_CELLS = ["S"] + [f"Q{b}" for b in BUDGETS] + ["F"]


def run_digest(directory: Path | None = None) -> str:
    """SHA-256 over the package modules that can change a run (every module but the analysis-only ones)."""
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


# --- conditions -------------------------------------------------------------------------------------------------------


def condition_config_at(scale: float) -> FleetConfig:
    return condition_config(BASE, s3.condition_spec(LOAD, scale))


def condition(role: str = MAIN) -> dict:
    """A scale's name, configuration and quantizer thresholds by STUDY-003's rule: the broadcast lead plus the
    refinement's median service, and the lead plus the direct precise path's median excess over the coarse stage, both
    at the scale (profile medians times the integer scale, as the run charges them)."""
    scale = SCALES[role]
    profile = s3.load_profile(PROFILE_PATH)
    medians = {"coarse": profile.median_service_us("fast"), "refine": profile.median_service_us("refine"),
               "precise": profile.median_service_us("precise")}
    at_scale = {path: math.ceil(value * scale) for path, value in medians.items()}
    lead = BASE.feedback_lead_us
    return {"role": role, "scale": scale, "name": s3.condition_name(LOAD, scale), "config": condition_config_at(scale),
            "median_service_us": at_scale,
            "thresholds_us": [lead + at_scale["refine"], lead + at_scale["precise"] - at_scale["coarse"]]}


# --- cells ------------------------------------------------------------------------------------------------------------


def cell_parts(cell: str) -> tuple[str, str]:
    """The kind and budget of a cell: S has no broadcast, F a free symbol at every opportunity."""
    kind = cell[0]
    if kind not in KIND or (kind in "SF" and len(cell) > 1) or (kind in "QN" and cell[1:] not in BUDGETS):
        raise ValueError(f"unknown cell {cell!r}")
    return kind, {"S": "0", "F": "1"}.get(kind, cell[1:])


def cell_method(cell: str, policy: Policy, thresholds, *, feedback: str | None = None, name: str | None = None) -> dict:
    """The cell's method: Q and N (and the masked resource arm) on the Bernoulli calendar of their budget; F reads the
    same quantized symbol at every opportunity at no airtime; S has no broadcast."""
    kind, budget = cell_parts(cell)
    feedback = feedback or KIND[kind]
    calendar = ("bernoulli", p_value(budget)) if feedback in ("quantized", "uninformative", "masked", "constant") else ()
    return Method(name or cell, True, feedback, policy, tuple(thresholds) if feedback != "silent" else (),
                  calendar=calendar).describe()


def quota(cell: str) -> int:
    return BUDGET["candidates"]["S" if cell == "S" else "other"]


def anchor(action: str) -> Policy:
    return Policy("fixed", low=Action(action))


# --- running tasks ----------------------------------------------------------------------------------------------------

_PROFILES: dict = {}


def _init(paths: dict) -> None:
    global _PROFILES
    _PROFILES = {name: s3.load_profile(Path(path)) for name, path in paths.items()}
    s5._init(paths)


def probe_progressive(result, config) -> dict:
    """Always-progressive probe: waits and refinement services (STUDY-003's definitions), the progressive outcomes and
    the processor crowding counts against the shadow queue without refinements, with decision 0010's horizon."""
    raw = result.diagnostics["raw"]
    outcomes = {k.split("|", 1)[1]: v for k, v in result.diagnostics["counts"].items() if k.startswith("progressive|")}
    counts: dict = {}
    horizon = config.ticks * config.period_us
    for group in range(config.groups):
        frames = [f for f in result.cpu_log if f["group"] == group]
        for key, value in ante.crowding(frames, config.period_us, config.warmup_ticks, horizon).items():
            counts[key] = counts.get(key, 0) + value
    services = {path: sorted(f["service_us"][path] for f in result.cpu_log if f["tick"] >= config.warmup_ticks)
                for path in ("fast", "refine", "precise")}
    tails = {path: {f"p{p}": values[min(int(p / 100 * len(values)), len(values) - 1)] for p in (50, 90, 99)}
             for path, values in services.items()}
    return {"waits_us": raw["waits_us"].get("progressive", []), "refine_us": raw["refine_us"], "outcomes": outcomes,
            "crowding": counts, "service_tails_us": tails, "skipped_cpu": result.counts["skipped_cpu"]}


def _run(task: dict) -> dict:
    """One run: an antecedent probe (never the closed-loop cost) or an ordinary STUDY-005 run."""
    extract = task.get("extract")
    if extract not in ("probe_progressive", "probe_predict"):
        return s5._run(task)
    started = time.perf_counter()
    out = {"key": task["key"]}
    try:
        config = config_from_dict(task["config"])
        scenario = make_scenario(config, task["namespace"], task["condition"], task["episode"])
        result = run_episode(config, scenario, method_from_dict(task["method"]), _PROFILES[task["profile"]],
                             diagnose=task.get("diagnose", False), record=task.get("record", False),
                             trace=task.get("trace", False), cpu_log=task.get("cpu_log", False))
        if extract == "probe_progressive":
            out["probe"] = probe_progressive(result, config)
        else:
            out["rows"], out["left_out"] = s4.predict_rows(result, config, task["episode"])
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
    return s5.task(key, config, namespace, condition_name, episode, method, **options)


def cache_key(tasks: list[dict], source: str, extra: object = None) -> str:
    return digest({"tasks": tasks, "run_sha256": source, "extra": extra})


def cached_pool(path: Path, tasks: list[dict], workers: int, source: str, *, extra: object = None) -> list[dict]:
    """Run ``tasks`` once; a saved batch is reused only when its key matches in full."""
    key = cache_key(tasks, source, extra)
    if path.exists():
        saved = lp.read_gz(path)
        if saved.get("cache_key") == key:
            return saved["results"]
    results = run_pool(tasks, workers)
    run_unchanged(source)
    lp.write_gz(path, {"cache_key": key, "results": results})
    return results


def environment() -> dict:
    return {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
            "logical_processors": multiprocessing.cpu_count()}


# --- H2's antecedent (decision 0010) ----------------------------------------------------------------------------------

ANTECEDENT_PLAN = {
    "study": "STUDY-006",
    "purpose": "H2's antecedent on the progressive race (decision 0010) at three processor scales, read on fixed-action "
               "probes before any closed-loop comparison; H2 is judged only at the main scale",
    "decision": "docs/decisions/0010-crowding-antecedent.md",
    "main": MAIN,
    "conditions": {role: s3.condition_name(LOAD, scale) for role, scale in SCALES.items()},
    "probes": {
        "progressive": {"method": "always progressive, silent", "namespace": NAMESPACES["antecedent"],
                        "episodes": [0, 400], "records": "waits, refinement services, progressive outcomes, service "
                                                         "tails and the processor job log; no cost"},
        "predict": {"method": "always progressive with the quantized broadcast at every opportunity, at the scale's "
                              "thresholds",
                    "train": {"namespace": NAMESPACES["predict_train"], "episodes": [0, 100]},
                    "test": {"namespace": NAMESPACES["predict_test"], "episodes": [0, 100]},
                    "records": "every decision's legal record and whether the frame reached the follower by the "
                               "next control tick; no cost"},
    },
    "ratio": {"definition": "the race ratio: upper median of the wait from a progressive frame's first result to the "
                            "start of its data frame, over the refinement's median service at the scale",
              "original": "STUDY-003's ratio with the direct precise path's median excess over the coarse stage as "
                          "the denominator, reported only",
              "band": [1 / 3, 3], "level": 0.95, "resamples": 2000, "seed": ["study006", "ratio"], "min_values": 1000,
              "rule": "covered when the bootstrap interval lies in the band, not covered when it lies outside, "
                      "otherwise insufficient precision"},
    "predictability": s4.ANTECEDENT_PLAN["predictability"],
    "crowding": {**s4.ANTECEDENT_PLAN["crowding"],
                 "horizon": "a frame whose first job ends after the run's last instant never submitted its "
                            "refinement, and the replay does not require it (decision 0010)"},
    "combination": "the antecedent is covered when all three parts are, not covered when any part is not, otherwise "
                   "insufficient precision; only a covered antecedent at the main scale lets the closed-loop comparison "
                   "judge H2 conditionally, and every other reading still reports the comparison",
}


def json_round(document: object) -> object:
    return s4.json_round(document)


def antecedent_plan() -> dict:
    return {**ANTECEDENT_PLAN, "profile_sha256": sha256_file(PROFILE_PATH),
            "thresholds_us": {role: condition(role)["thresholds_us"] for role in SCALES}}


def command_antecedent_plan(args: argparse.Namespace) -> int:
    write_json(Path(args.out), antecedent_plan())
    print(f"antecedent plan -> {args.out}")
    return 0


def check_antecedent_plan(plan: dict) -> None:
    if plan != json_round(antecedent_plan()):
        raise SystemExit("the antecedent plan on disk is not this code's plan, or the profile changed")


def antecedent_tasks(plan: dict) -> list[dict]:
    probes = plan["probes"]
    tasks = []
    for role in SCALES:
        c = condition(role)
        config = config_to_dict(c["config"])
        progressive = s4.fixed_method("always_progressive", True, "silent", "progressive")
        first, last = probes["progressive"]["episodes"]
        tasks += [task(["progressive", role, e], config, probes["progressive"]["namespace"], c["name"], e,
                       progressive, diagnose="raw", cpu_log=True, extract="probe_progressive")
                  for e in range(first, last)]
        quantized = s4.fixed_method("always_progressive_quantized", True, "quantized", "progressive",
                                    c["thresholds_us"])
        for part in ("train", "test"):
            first, last = probes["predict"][part]["episodes"]
            tasks += [task(["predict", role, part, e], config, probes["predict"][part]["namespace"], c["name"], e,
                           quantized, record=True, trace=True, extract="probe_predict")
                      for e in range(first, last)]
    return tasks


def command_antecedent(args: argparse.Namespace) -> int:
    plan = read_json(ANTECEDENT_PLAN_PATH)
    check_antecedent_plan(plan)
    if not args.allow_uncommitted and not s3.committed(ANTECEDENT_PLAN_PATH):
        raise SystemExit("commit the antecedent plan before its probes")
    source, started = run_digest(), time.perf_counter()
    tasks = antecedent_tasks(plan)
    results = run_pool(tasks, args.workers)
    run_unchanged(source)
    meta = {"plan_sha256": sha256_file(ANTECEDENT_PLAN_PATH), "run_sha256": source, "runs": len(results),
            "workers": args.workers, "wall_s": time.perf_counter() - started,
            "run_wall_s": ordered_sum(r["wall_s"] for r in results),
            "peak_worker_memory_mb": max(r["peak_memory_mb"] or 0 for r in results), **environment()}
    progressive = {"meta": meta, "conditions": {role: {} for role in SCALES}}
    predict = {"meta": meta, "conditions": {role: {"train": [], "test": [], "left_out": {}} for role in SCALES}}
    for r in results:
        if r["key"][0] == "progressive":
            progressive["conditions"][r["key"][1]][str(r["key"][2])] = r["probe"]
        else:
            _, role, part, e = r["key"]
            predict["conditions"][role][part].extend(r["rows"])
            left = predict["conditions"][role]["left_out"].setdefault(part, {})
            for k, v in r["left_out"].items():
                left[k] = left.get(k, 0) + v
    lp.write_gz(PROBES_PATH, progressive)
    lp.write_gz(PREDICT_PATH, predict)
    print(f"antecedent probes: {len(results)} runs in {meta['wall_s']:.0f} s -> {PROBES_PATH}, {PREDICT_PATH}")
    return command_antecedent_analyze(args)


def ratio_part(waits: list, denominator: float, rule: dict, seed_name: str) -> dict:
    boot = ante.bootstrap_median(waits, derive_seed(*rule["seed"], seed_name), rule["resamples"], rule["level"])
    out = {"median_wait_us": boot["median"], "denominator_us": denominator, "ratio": boot["median"] / denominator,
           "low": boot["low"] / denominator, "high": boot["high"] / denominator, "level": rule["level"],
           "episodes": boot["episodes"], "waits": boot["values"], "band": rule["band"]}
    out["verdict"] = (ante.band_verdict(out["low"], out["high"], tuple(rule["band"]))
                      if boot["values"] >= rule["min_values"] else "insufficient precision")
    return out


def analyze_antecedent(plan: dict, progressive: dict, predict: dict) -> dict:
    out = {"plan_sha256": sha256_file(ANTECEDENT_PLAN_PATH), "probes_sha256": sha256_file(PROBES_PATH),
           "predict_sha256": sha256_file(PREDICT_PATH), "main": MAIN, "conditions": {}}
    rule = plan["ratio"]
    for role in SCALES:
        c = condition(role)
        runs = progressive["conditions"][role]
        episodes = sorted(runs, key=int)
        medians = c["median_service_us"]
        waits = [runs[e]["waits_us"] for e in episodes]
        race = ratio_part(waits, medians["refine"], rule, f"{c['name']}|race")
        original = ratio_part(waits, medians["precise"] - medians["coarse"], rule, f"{c['name']}|original")
        outcomes: dict = {}
        crowd: dict = {}
        shares = []
        for e in episodes:
            for k, v in runs[e]["outcomes"].items():
                outcomes[k] = outcomes.get(k, 0) + v
            counts = runs[e]["crowding"]
            for k, v in counts.items():
                crowd[k] = crowd.get(k, 0) + v
            shares.append(counts["crowded"] / counts["charged"])
        refines = [v for e in episodes for v in runs[e]["refine_us"]]
        refined = outcomes.get("refined_sent", 0)
        coarse = outcomes.get("coarse_sent_refine_later", 0) + outcomes.get("coarse_sent_no_refine", 0)
        interval = mean_interval(shares, plan["crowding"]["level"])
        crowding = {"share": interval.as_dict(), "counts": crowd, "margin": plan["crowding"]["margin"],
                    "verdict": ante.threshold_verdict(interval.low, interval.high, plan["crowding"]["margin"])}
        rules = plan["predictability"]
        prediction = ante.predictability(predict["conditions"][role]["train"], predict["conditions"][role]["test"],
                                         rules["penalty"], rules["margin"], rules["level"], rules["min_class"],
                                         rules["min_episodes"])
        prediction["left_out"] = predict["conditions"][role]["left_out"]
        prediction["train_decisions"] = len(predict["conditions"][role]["train"])
        parts = {"ratio": race["verdict"], "predictability": prediction["verdict"], "crowding": crowding["verdict"]}
        out["conditions"][role] = {
            "name": c["name"], "scale": c["scale"], "ratio": race, "original_ratio": original,
            "predictability": prediction, "crowding": crowding,
            "descriptive": {
                "q": refined / (refined + coarse) if refined + coarse else None, "refined_on_air": refined,
                "coarse_on_air": coarse, "progressive_outcomes": outcomes,
                "refine_service_us": {"mean": ordered_sum(refines) / len(refines) if refines else None,
                                      "median": ante.upper_median(refines) if refines else None, "n": len(refines)},
                "median_service_us": medians,
                "service_tails_us": {path: {p: ante.upper_median([runs[e]["service_tails_us"][path][p]
                                                                  for e in episodes])
                                            for p in ("p50", "p90", "p99")} for path in ("fast", "refine", "precise")},
                "skipped_cpu": sum(runs[e]["skipped_cpu"] for e in episodes)},
            "parts": parts, "antecedent": ante.combine(parts)}
    out["h2_judged"] = out["conditions"][MAIN]["antecedent"] == "covered"
    return out


def command_antecedent_analyze(args: argparse.Namespace) -> int:
    plan = read_json(ANTECEDENT_PLAN_PATH)
    check_antecedent_plan(plan)
    result = analyze_antecedent(plan, lp.read_gz(PROBES_PATH), lp.read_gz(PREDICT_PATH))
    write_json(ANTECEDENT_PATH, result)
    for role, entry in result["conditions"].items():
        print(f"{entry['name']}: race ratio {entry['ratio']['ratio']:.3f} [{entry['ratio']['low']:.3f}, "
              f"{entry['ratio']['high']:.3f}] {entry['parts']['ratio']} (original {entry['original_ratio']['ratio']:.3f}); "
              f"message Brier gain {entry['predictability']['contrasts']['message']['mean']:.5f} "
              f"{entry['parts']['predictability']}; crowded share {entry['crowding']['share']['mean']:.4f} "
              f"{entry['parts']['crowding']} -> {entry['antecedent']}")
    print(f"H2 judged at {MAIN}: {result['h2_judged']} -> {ANTECEDENT_PATH}")
    return 0


# --- training ---------------------------------------------------------------------------------------------------------

STRIP = s5.STRIP


def train_path(side: str) -> Path:
    return CALIBRATION_DIR / f"train-{side}.json.gz"


def select_path(side: str) -> Path:
    return CALIBRATION_DIR / f"select-{side}.json.gz"


def finalists_path(side: str) -> Path:
    return CALIBRATION_DIR / f"finalists-{side}.json"


def side_cells(side: str) -> list[str]:
    """The main side trains S, every Q_p and F; the null side trains N at p†, fixed by the main finalists."""
    if side == "main":
        return list(MAIN_CELLS)
    if side == "null":
        return [f"N{read_json(finalists_path('main'))['p_dagger']}"]
    raise ValueError(f"unknown side {side!r}")


def train_cell(cell: str, c: dict, episodes: list, workers: int, source: str) -> tuple[dict, int]:
    """Anchors on whole episodes, the best as base, recorded draws of eligible decisions and every forced alternative
    there, cut at STUDY-002's window (STUDY-005's training, cell by cell)."""
    kind, _ = cell_parts(cell)
    config, config_dict = c["config"], config_to_dict(c["config"])
    namespace, window = NAMESPACES["train"], BUDGET["window"]
    checkpoint = RUNS_DIR / "train"
    stem = cell.replace("/", "_")
    anchor_tasks = [task(["anchor", cell, a, e], config_dict, namespace, c["name"], e,
                         cell_method(cell, anchor(a), c["thresholds_us"])) for a in ACTIONS for e in episodes]
    anchors = cached_pool(checkpoint / f"{stem}-anchors.json.gz", anchor_tasks, workers, source)
    costs = {a: [r["cost"] for r in anchors if r["key"][2] == a] for a in ACTIONS}
    means = {a: s3._mean(costs[a]) for a in ACTIONS}
    base = min(ACTIONS, key=lambda a: (means[a], ACTIONS.index(a)))
    base_method = cell_method(cell, anchor(base), c["thresholds_us"])
    base_tasks = [task(["base", cell, e], config_dict, namespace, c["name"], e, base_method, record=True,
                       sample={"seed": [namespace, c["name"], cell, e], "count": BUDGET["train_decisions"],
                               "window": window}) for e in episodes]
    bases = {r["key"][2]: r for r in cached_pool(checkpoint / f"{stem}-bases.json.gz", base_tasks, workers, source)}
    branch_tasks = [task(["branch", cell, e, d["group"], d["tick"], alt], config_dict, namespace, c["name"], e,
                         base_method, record=True, forced=[[d["group"], d["tick"], alt]],
                         stop_tick=d["tick"] + window + 1, pick=[d["group"], d["tick"]])
                    for e, run in bases.items() for d in run["decisions"] for alt in ACTIONS if alt != base]
    branches = cached_pool(checkpoint / f"{stem}-branches.json.gz", branch_tasks, workers, source)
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
        raise RuntimeError(f"{cell}: {mismatches} branches did not share their baseline's prefix")
    decisions = [{"episode": e, **{k: d[k] for k in STRIP if k in d}}
                 for e, run in sorted(bases.items()) for d in run["decisions"]]
    entry = {"anchor_costs": costs, "anchor_means": means, "base": base, "decisions": decisions, "rows": rows,
             "ranking": s3.rank_cell(f"progressive-{INFO[kind]}", base, rows)}
    return entry, len(anchor_tasks) + len(base_tasks) + len(branch_tasks)


def command_train(args: argparse.Namespace) -> int:
    source, started = run_digest(), time.perf_counter()
    episodes = list(range(BUDGET["train_episodes"]))
    c = condition(MAIN)
    side = args.side
    document = {"side": side, "condition": c["name"], "thresholds_us": c["thresholds_us"], "cells": {},
                "namespace": NAMESPACES["train"], "episodes": episodes, "budget": BUDGET, "run_sha256": source}
    if side == "null":
        document["finalists_sha256"] = sha256_file(finalists_path("main"))
    runs = 0
    for cell in side_cells(side):
        entry, count = train_cell(cell, c, episodes, args.workers, source)
        document["cells"][cell] = entry
        runs += count
        print(f"{cell:6s} base {entry['base']:11s} {len(entry['rows'])} branches, "
              f"{time.perf_counter() - started:.0f} s", flush=True)
    run_unchanged(source)
    document.update(runs=runs, wall_s=time.perf_counter() - started, workers=args.workers)
    content = lp.write_gz(train_path(side), document)
    print(f"trained {side}: {runs} runs -> {train_path(side)} (content sha256 {content[:16]})", flush=True)
    return 0


# --- families ---------------------------------------------------------------------------------------------------------

OLD_GRID = s5.OLD_GRID
NEW_GRID = s5.NEW_GRID
MIN_SUPPORT = s5.MIN_SUPPORT


def build_families(main: dict, cells: dict) -> dict:
    """Every cell's candidates in order, without two of the same behaviour on the main side's training views.

    STUDY-005's construction: anchors; four rules shared by every cell (the first two nested tables of the silent
    ranking and the STUDY-004 regression on the silent records at its first two grid points, all pure history); then the
    cell's own rules in a fixed rotation (a broadcast or free cell alternates the staleness-aware method, the STUDY-004
    regression, the staleness-aware method and the next ranking table; the silent cell the regression and the tables).
    ``cells`` maps each cell to its training entry; the feature specs and the views that detect duplicates are always
    the main side's, so a later cell (N at p†) is built on the same footing."""
    thresholds = main["thresholds_us"]
    feature_specs = s5.specs(main)
    views = s5.views_of(main)
    fits: dict = {}
    s_entry = main["cells"]["S"]
    s_base = s_entry["base"]

    def alternatives(base):
        return [a for a in ACTIONS if a != base]

    def rows_of(cell):
        source = {"cells": {cell: cells[cell]}}
        return s5.contrast_rows(source, cell)

    def old_fit(cell, spec, penalty):
        key = ("old", cell, spec, penalty)
        if key not in fits:
            entry = s_entry if cell == "S" else cells[cell]
            rows = s5.contrast_rows({"cells": {cell: entry}}, cell)
            fits[key] = cm.fit_contrasts(rows, feature_specs[spec], alternatives(entry["base"]), penalty)
        return fits[key]

    def new_fit(cell, h, m):
        key = ("new", cell, h, m)
        if key not in fits:
            fits[key] = sm.fit(rows_of(cell), feature_specs["history"], alternatives(cells[cell]["base"]), h, m,
                               MIN_SUPPORT)
        return fits[key]

    shared = []
    for k in (1, 2):
        if k <= len(s_entry["ranking"]):
            shared.append(("shared_old", {"source": "S", "k": k, "base": s_base,
                                          "actions": s5.nested(s_entry["ranking"], k)}))
    for penalty, margin in OLD_GRID[:2]:
        shared.append(("shared_regression", {"source": "S", "penalty": penalty, "margin": margin, "base": s_base}))

    families = {}
    for cell, entry_of_cell in cells.items():
        kind, _ = cell_parts(cell)
        base = entry_of_cell["base"]
        entries, log, signatures = [], [], {}
        target = quota(cell)

        def offer(entry: dict, policy: Policy) -> None:
            if len(entries) >= target:
                return
            method = cell_method(cell, policy, thresholds)
            sig = s5.signature(method, views)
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
        tables = iter(range(1, len(entry_of_cell["ranking"]) + 1))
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
                table = s5.nested(entry_of_cell["ranking"], k)
                offer({"kind": "own_table", "k": k, "base": base, "actions": table},
                      s3.table_policy(INFO[kind], base, table))
        families[cell] = {"candidates": entries, "duplicates": log, "distinct": len(entries), "quota": target,
                          "exhausted": len(entries) < target}
    summary = {}
    for key, value in sorted(fits.items(), key=lambda kv: repr(kv[0])):
        if key[0] == "old":
            summary["|".join(map(str, key))] = {a: {k: f[k] for k in ("intercept", "records", "tokens", "residual_sd")}
                                                for a, f in value.items()}
        else:
            summary["|".join(map(str, key))] = {a: {"message": f["message"], "support": f["support"]}
                                                for a, f in value.items()}
    return {"families": families, "specs": {k: {"history_cuts": [[n, list(c)] for n, c in v["history_cuts"]],
                                                "split": v["split"], "interactions": list(v["interactions"])}
                                            for k, v in feature_specs.items()}, "fits": summary}


# --- selection --------------------------------------------------------------------------------------------------------


def load_train(side: str, source: str) -> dict:
    train = lp.read_gz(train_path(side))
    if train["run_sha256"] != source:
        raise SystemExit(f"the code changed since training the {side} side; train again")
    return train


def families_of(side: str, source: str) -> dict:
    main = load_train("main", source)
    cells = main["cells"] if side == "main" else load_train("null", source)["cells"]
    return build_families(main, cells)


def command_select(args: argparse.Namespace) -> int:
    source, started = run_digest(), time.perf_counter()
    episodes = list(range(BUDGET["select_episodes"]))
    namespace = NAMESPACES["select"]
    side = args.side
    c = condition(MAIN)
    built = families_of(side, source)
    bases = {cell: entry["base"] for cell, entry in load_train(side, source)["cells"].items()}
    config_dict = config_to_dict(c["config"])
    tasks = [task([cell, entry["index"], e], config_dict, namespace, c["name"], e, entry["method"],
                  keep=["cost", "ledger", "counts", "diagnostics", "feedback_log"], diagnose=True, feedback_log=True)
             for cell, family in built["families"].items() for entry in family["candidates"] for e in episodes]
    runs = {tuple(r["key"]): r for r in cached_pool(RUNS_DIR / "select" / f"{side}.json.gz", tasks, args.workers,
                                                     source)}
    out = {"side": side, "condition": c["name"], "thresholds_us": c["thresholds_us"], "namespace": namespace,
           "episodes": episodes, "train_sha256": {s: sha256_file(train_path(s)) for s in ("main", side)},
           "run_sha256": source, "specs": built["specs"], "fits": built["fits"], "cells": {}, "runs": len(tasks)}
    for cell, family in built["families"].items():
        for entry in family["candidates"]:
            mine = [runs[(cell, entry["index"], e)] for e in episodes]
            entry["costs"] = [r["cost"] for r in mine]
            entry["mean_J"] = s3._mean(entry["costs"])
            entry["feedback_us"] = s3._mean(r["ledger"]["feedback"] for r in mine)
            entry["message_changed"] = sum(sum(r["feedback_log"]["changed"].values()) for r in mine)
            entry["counts"] = {k: sum(r["counts"].get(k, 0) for r in mine)
                               for k in ("fast", "precise", "progressive", "skipped_cpu")}
        candidates = family["candidates"]
        ranked = sorted(candidates, key=lambda x: (x["mean_J"], x["index"]))
        out["cells"][cell] = {**family, "selected": ranked[0]["index"], "ranked": [x["index"] for x in ranked],
                              "base": bases[cell]}
        print(f"{cell:6s} {family['distinct']:2d}/{family['quota']} distinct, selected {ranked[0]['index']:2d} "
              f"({ranked[0]['kind']}) J {ranked[0]['mean_J']:.5f}", flush=True)
    run_unchanged(source)
    out["wall_s"] = time.perf_counter() - started
    content = lp.write_gz(select_path(side), out)
    print(f"selected {side} -> {select_path(side)} (content sha256 {content[:16]})", flush=True)
    return 0


# --- finalists --------------------------------------------------------------------------------------------------------


def winner(select: dict, cell: str) -> dict:
    entry = select["cells"][cell]
    return entry["candidates"][entry["selected"]]


def top(select: dict, cell: str, k: int) -> list[dict]:
    entry = select["cells"][cell]
    return [entry["candidates"][i] for i in entry["ranked"][:k]]


def finalist_arms(side: str, source: str) -> dict:
    """Four finalists per side, named ``<side letter>/<label>``: the four best silent rules, the four budget winners,
    the four best free-symbol rules; or the four best null rules at p†."""
    k = BUDGET["finalists"]
    arms = {}
    if side == "main":
        select = lp.read_gz(select_path("main"))
        if select["run_sha256"] != source:
            raise SystemExit("the code changed since selection")
        for rank, entry in enumerate(top(select, "S", k)):
            arms[f"S/{rank}"] = {"cell": "S", "index": entry["index"], "method": entry["method"]}
        for b in BUDGETS:
            entry = winner(select, f"Q{b}")
            arms[f"Q/{b}"] = {"cell": f"Q{b}", "index": entry["index"], "method": entry["method"]}
        for rank, entry in enumerate(top(select, "F", k)):
            arms[f"F/{rank}"] = {"cell": "F", "index": entry["index"], "method": entry["method"]}
    else:
        select = lp.read_gz(select_path("null"))
        if select["run_sha256"] != source:
            raise SystemExit("the code changed since selection")
        (cell,) = select["cells"]
        for rank, entry in enumerate(top(select, cell, k)):
            arms[f"N/{rank}"] = {"cell": cell, "index": entry["index"], "method": entry["method"]}
    return arms


def choose(arms: dict, means: dict, letter: str) -> str:
    """The finalist of a side with the lowest mean J on the finalist episodes; ties go to the earlier label (the better
    selection rank, or the smaller budget)."""
    labels = [a for a in arms if a.startswith(f"{letter}/")]
    return min(labels, key=lambda a: (means[a], labels.index(a)))


def command_finalists(args: argparse.Namespace) -> int:
    source, started = run_digest(), time.perf_counter()
    side = args.side
    c = condition(MAIN)
    config_dict = config_to_dict(c["config"])
    episodes = list(range(BUDGET["finalist_episodes"]))
    arms = finalist_arms(side, source)
    tasks = [task([label, e], config_dict, NAMESPACES["finalists"], c["name"], e, arm["method"],
                  keep=["cost", "ledger"]) for label, arm in arms.items() for e in episodes]
    runs = cached_pool(RUNS_DIR / f"finalists-{side}.json.gz", tasks, args.workers, source)
    costs = {label: [r["cost"] for r in runs if r["key"][0] == label] for label in arms}
    means = {label: s3._mean(v) for label, v in costs.items()}
    feedback = {label: s3._mean(r["ledger"]["feedback"] for r in runs if r["key"][0] == label) for label in arms}
    document = {"side": side, "namespace": NAMESPACES["finalists"], "episodes": episodes, "run_sha256": source,
                "select_sha256": sha256_file(select_path(side)),
                "arms": {label: {k: v for k, v in arm.items() if k != "method"} | {"name": arm["method"]["name"]}
                         for label, arm in arms.items()},
                "means": means, "feedback_us": feedback, "costs": costs,
                "rule": "per side, the finalist with the lowest mean J on these episodes; ties go to the better "
                        "selection rank or, for the budget winners, the smaller p",
                "wall_s": time.perf_counter() - started, "runs": len(tasks)}
    if side == "main":
        chosen = {letter: choose(arms, means, letter) for letter in "SQF"}
        document["chosen"] = {letter: {"label": label, **document["arms"][label]} for letter, label in chosen.items()}
        document["p_dagger"] = chosen["Q"].split("/", 1)[1]
    else:
        label = choose(arms, means, "N")
        document["chosen"] = {"N": {"label": label, **document["arms"][label]}}
    run_unchanged(source)
    write_json(finalists_path(side), document)
    for label in arms:
        print(f"{label:6s} J {means[label]:.5f} feedback {feedback[label]:.0f} us")
    chosen_text = ", ".join(f"{k}: {v['label']}" for k, v in document["chosen"].items())
    print(f"chosen {chosen_text} -> {finalists_path(side)}")
    return 0


def register(commands) -> None:
    parser = commands.add_parser("antecedent-plan", help="write decision 0010's executable test of H2's antecedent")
    parser.add_argument("--out", default=str(ANTECEDENT_PLAN_PATH))
    parser.set_defaults(run=command_antecedent_plan)
    parser = commands.add_parser("antecedent", help="run the antecedent probes and read the three parts")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.set_defaults(run=command_antecedent)
    parser = commands.add_parser("antecedent-analyze", help="read the three parts from saved probes")
    parser.set_defaults(run=command_antecedent_analyze)
    for name, handler, text in (("train", command_train, "forced-branch training of a side's cells"),
                                ("select", command_select, "families and whole-episode selection"),
                                ("finalists", command_finalists, "fix each side's arm among four finalists")):
        parser = commands.add_parser(name, help=text)
        parser.add_argument("--workers", type=int, default=6)
        parser.add_argument("--side", choices=("main", "null"), default="main")
        parser.set_defaults(run=handler)
