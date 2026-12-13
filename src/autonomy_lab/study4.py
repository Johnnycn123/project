"""STUDY-004 command line: can paid feedback reach the engineering threshold under high load?

Stages, in order, and where their evidence goes (``studies/study_004``):

* ``antecedent-plan`` writes the executable test of H2's antecedent (``antecedent/plan.json``); it must be
  committed before ``antecedent`` runs its fixed-action probes, which keep no closed-loop cost
  (``antecedent/probes.json.gz``, ``antecedent/predict.json.gz``), and ``antecedent-analyze`` reads them
  (``antecedent/antecedent.json``).
* ``study4_family`` holds the calibration: forced-branch training, the families of the old ranking and the new
  contrast regression, whole-episode selection, the pilot, the frozen protocol and the held-out runs.
* ``study4_analysis`` holds the analysis, tables, figures and replays; ``study4_cli`` joins the command sets.

Stages that run episodes are tied by the run digest: the package source without the modules that only read
results or parse arguments. Every random stream is derived from its namespace path with SHA-256; closed-loop
results are virtual time.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import multiprocessing
import platform
import random
import time
from pathlib import Path

from . import antecedent as ante
from . import ladder_profile as lp
from . import study3 as s3
from .calibration import derive_seed
from .conditional import local_view
from .enumeration import Action
from .fleet import Method, Policy, make_scenario, rich_features, run_episode
from .numeric import ordered_sum
from .stats import mean_interval
from .study import (BASE, _peak_memory_mb, condition_config, config_from_dict, config_to_dict, method_from_dict,
                    read_json, sha256_file, write_json)

STUDY_DIR = Path("studies") / "study_004"
ANTECEDENT_DIR = STUDY_DIR / "antecedent"
ANTECEDENT_PLAN_PATH = ANTECEDENT_DIR / "plan.json"
PROBES_PATH = ANTECEDENT_DIR / "probes.json.gz"
PREDICT_PATH = ANTECEDENT_DIR / "predict.json.gz"
ANTECEDENT_PATH = ANTECEDENT_DIR / "antecedent.json"
RUNS_DIR = Path("runs") / "study_004"
PROFILE_PATH = s3.PROFILE_PATH
OPPORTUNITY_PATH = s3.OPPORTUNITY_PATH
DELTA_J = s3.DELTA_J

# The task fixes both conditions from STUDY-003's opportunity statistics: the main condition and the mechanism
# contrast at the same load. STUDY-003's main condition is a historical reference only.
CONDITIONS = {"main": {"load": 0.65, "cpu_scale": 8}, "mechanism": {"load": 0.65, "cpu_scale": 4}}
ANALYSIS_ONLY = ("study3_analysis.py", "study3_cli.py", "study4_analysis.py", "study4_cli.py", "svgplot.py")


def run_digest(directory: Path | None = None) -> str:
    """SHA-256 over the package modules that can change a run, as ``study3.run_digest`` computes it."""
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


def condition(role: str, path: Path = OPPORTUNITY_PATH) -> dict:
    """A condition's name, configuration and quantizer thresholds: the broadcast lead plus the refinement's median
    service, and the lead plus the direct precise path's median excess over the coarse stage, at the condition's
    processor scale (STUDY-003's rule), from the committed opportunity statistics."""
    spec = CONDITIONS[role]
    name = s3.condition_name(spec["load"], spec["cpu_scale"])
    entry = read_json(path)["conditions"][name]
    medians, lead = entry["median_service_us"], BASE.feedback_lead_us
    config = condition_config(BASE, s3.condition_spec(spec["load"], spec["cpu_scale"]))
    return {"role": role, "name": name, "load": spec["load"], "cpu_scale": spec["cpu_scale"], "config": config,
            "thresholds_us": [lead + medians["refine"], lead + medians["precise"] - medians["coarse"]],
            "median_service_us": medians, "opportunity": {k: entry[k] for k in ("in_time_share", "h2_ratio",
                                                                                 "first_job_delay_us_mean")}}


def fixed_method(name: str, progressive: bool, feedback: str, action: str, thresholds=()) -> dict:
    return Method(name, progressive, feedback, Policy("fixed", low=Action(action)),
                  tuple(thresholds) if feedback in ("quantized", "constant", "free") else ()).describe()


# --- running tasks ----------------------------------------------------------------------------------------------

_PROFILES: dict = {}


def _init(paths: dict) -> None:
    global _PROFILES
    _PROFILES = {name: s3.load_profile(Path(path)) for name, path in paths.items()}


def predict_rows(result, config, episode: int) -> tuple[list[dict], dict]:
    """Eligible decisions of a fixed-action probe with their legal record and whether the frame's result reached
    the follower by the next control tick; and the denominators of the frames left out."""
    delivered = {}
    for row in result.trace["rows"]:
        if "frame" in row:
            delivered[(row["group"], row["frame"])] = row["delivered"]
    rows, left = [], {"skipped": 0, "dark": 0, "warmup": 0, "end": 0}
    for d in result.decisions:
        if d["skipped"]:
            left["skipped"] += 1
            continue
        if d["dark"]:
            left["dark"] += 1
            continue
        if d["tick"] < config.warmup_ticks:
            left["warmup"] += 1
            continue
        if d["tick"] > config.ticks - 2:
            left["end"] += 1
            continue
        view = local_view(d)
        values = rich_features(view)
        reached = delivered[(d["group"], d["tick"])]
        rows.append({"episode": episode, "group": d["group"], "tick": d["tick"],
                     **{name: values[name] for name in ante.H_FEATURES + ("feedback_age_us",)},
                     **{name: bool(values[name]) for name in ante.H_FLAGS},
                     "symbol": None if view.feedback is None else view.feedback[0],
                     "y": int(reached is not None and reached[0] <= (d["tick"] + 1) * config.period_us)})
    return rows, left


def _probe_progressive(result, config) -> dict:
    """Always-progressive probe: waits and refinement services (STUDY-003's definitions), the progressive
    outcomes, and the processor crowding counts against the shadow queue without refinements."""
    raw = result.diagnostics["raw"]
    outcomes = {k.split("|", 1)[1]: v for k, v in result.diagnostics["counts"].items()
                if k.startswith("progressive|")}
    counts: dict = {}
    for group in range(config.groups):
        frames = [f for f in result.cpu_log if f["group"] == group]
        for key, value in ante.crowding(frames, config.period_us, config.warmup_ticks).items():
            counts[key] = counts.get(key, 0) + value
    services = {path: sorted(f["service_us"][path] for f in result.cpu_log
                             if f["tick"] >= config.warmup_ticks) for path in ("fast", "refine", "precise")}
    tails = {path: {f"p{p}": values[min(int(p / 100 * len(values)), len(values) - 1)] for p in (50, 90, 99)}
             for path, values in services.items()}
    return {"waits_us": raw["waits_us"].get("progressive", []), "refine_us": raw["refine_us"],
            "outcomes": outcomes, "crowding": counts, "service_tails_us": tails,
            "skipped_cpu": result.counts["skipped_cpu"]}


def _run(task: dict) -> dict:
    """One run. A probe returns only what its analysis reads and never the closed-loop cost."""
    started = time.perf_counter()
    out = {"key": task["key"]}
    try:
        config = config_from_dict(task["config"])
        scenario = make_scenario(config, task["namespace"], task["condition"], task["episode"])
        forced = {(g, k): Action(a) for g, k, a in task.get("forced", ())}
        extract = task.get("extract", "fields")
        result = run_episode(config, scenario, method_from_dict(task["method"]), _PROFILES[task["profile"]],
                             diagnose=task.get("diagnose", False), forced=forced, stop_tick=task.get("stop_tick"),
                             record=task.get("record", False), trace=task.get("trace", False),
                             cpu_log=task.get("cpu_log", False))
        if extract == "probe_progressive":
            out["probe"] = _probe_progressive(result, config)
        elif extract == "probe_predict":
            out["rows"], out["left_out"] = predict_rows(result, config, task["episode"])
        else:
            if not math.isfinite(result.cost):
                raise ArithmeticError(f"non-finite cost {result.cost}")
            for name in task["keep"]:
                value = getattr(result, name)
                out[name] = list(value) if name == "group_costs" else value
            if task.get("record"):
                decisions = list(result.decisions)
                if task.get("sample"):
                    sample = task["sample"]
                    eligible = [d for d in decisions if s3.eligibility(d, config, sample["window"]) is None]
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


def run_pool(tasks: list[dict], workers: int, profiles: dict, *, allow_failures: bool = False) -> list[dict]:
    """Run tasks in task order with the profiles loaded once per worker; stop at a failed run unless the stage keeps
    failures for a frozen rule."""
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


def environment() -> dict:
    return {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
            "logical_processors": multiprocessing.cpu_count()}


# --- H2's antecedent -----------------------------------------------------------------------------------------------

ANTECEDENT_PLAN = {
    "study": "STUDY-004",
    "purpose": "H2's antecedent at both conditions, read on fixed-action probes before any closed-loop comparison",
    "conditions": {role: s3.condition_name(c["load"], c["cpu_scale"]) for role, c in CONDITIONS.items()},
    "probes": {
        "progressive": {"method": "always progressive, silent", "namespace": "study004-antecedent",
                        "episodes": [0, 400], "records": "waits, refinement services, progressive outcomes, "
                                                         "service tails and the processor job log; no cost"},
        "predict": {"method": "always precise with the quantized broadcast at the condition's thresholds",
                    "train": {"namespace": "study004-predict-train", "episodes": [0, 100]},
                    "test": {"namespace": "study004-predict-test", "episodes": [0, 100]},
                    "records": "every decision's legal record and whether the frame reached the follower by the "
                               "next control tick; no cost"},
    },
    "ratio": {"definition": "STUDY-003: upper median of the wait from a progressive frame's first result to the start "
                            "of its data frame, over the direct precise path's median service minus the coarse "
                            "stage's at the condition's scale",
              "band": [1 / 3, 3], "level": 0.95, "resamples": 2000, "seed": ["study004", "ratio"],
              "min_values": 1000,
              "rule": "covered when the bootstrap interval lies in the band, not covered when it lies outside, "
                      "otherwise insufficient precision"},
    "predictability": {
        "target": "the frame decided now reaches the follower no later than the first control tick after its "
                  "sample; frames superseded, never sent or late count as not reached",
        "eligible": "decisions that are neither skipped by the processor nor dark, from the warm-up to the "
                    "second-to-last tick",
        "models": {"H": "group, quartile classes of the smoothed and latest grant delay, processor backlog and time "
                        "since the last grant and acknowledgement, the three transaction flags",
                   "H+T": "H and the class of the time since the latest broadcast arrived",
                   "H+T+S": "H+T, the latest symbol and its products with the group and the arrival class"},
        "fit": "logistic regression, unpenalised intercept, ridge penalty 1 on every token weight, Newton's method; "
               "cut points at the training quartiles",
        "penalty": 1.0, "level": 0.95, "margin": 0.0025, "min_class": 200, "min_episodes": 50,
        "score": "Brier score per test episode; differences paired by episode with a two-sided t interval",
        "rule": "the message increment Brier(H) - Brier(H+T+S): covered when its interval lies above the margin, "
                "not covered when below, otherwise (or without the minimum support) insufficient precision; the "
                "timing and symbol increments are reported apart"},
    "crowding": {
        "definition": "per charged frame, the replay of the leader's processor with fixed sample instants and drawn "
                      "services, with and without refinement jobs; crowded when its first job starts later or it "
                      "is skipped only because refinements were queued; the replay with refinements must equal "
                      "the logged schedule",
        "measure": "share of charged frames crowded, per episode", "level": 0.95, "margin": 0.01,
        "rule": "covered when the two-sided t interval lies above the margin, not covered when below, otherwise "
                "insufficient precision; waits, skips and missed control ticks with and without refinement are "
                "reported"},
    "combination": "the antecedent is covered when all three parts are, not covered when any part is not, otherwise "
                   "insufficient precision; only a covered antecedent lets the closed-loop comparison judge H2 "
                   "conditionally, and every other reading still reports the bounds within the condition",
}


def command_antecedent_plan(args: argparse.Namespace) -> int:
    document = {**ANTECEDENT_PLAN, "opportunity_sha256": sha256_file(OPPORTUNITY_PATH),
                "profile_sha256": sha256_file(PROFILE_PATH),
                "thresholds_us": {role: condition(role)["thresholds_us"] for role in CONDITIONS}}
    write_json(Path(args.out), document)
    print(f"antecedent plan -> {args.out}")
    return 0


def check_antecedent_plan(plan: dict) -> None:
    if {k: v for k, v in plan.items() if k in ANTECEDENT_PLAN} != json_round(ANTECEDENT_PLAN):
        raise SystemExit("the antecedent plan on disk is not this code's plan")
    if plan["opportunity_sha256"] != sha256_file(OPPORTUNITY_PATH) or plan["profile_sha256"] != sha256_file(PROFILE_PATH):
        raise SystemExit("the opportunity statistics or the profile changed since the plan")


def json_round(document: object) -> object:
    import json
    return json.loads(json.dumps(document))


def command_antecedent(args: argparse.Namespace) -> int:
    plan = read_json(ANTECEDENT_PLAN_PATH)
    check_antecedent_plan(plan)
    if not args.allow_uncommitted and not s3.committed(ANTECEDENT_PLAN_PATH):
        raise SystemExit("commit the antecedent plan before its probes")
    source, started = run_digest(), time.perf_counter()
    probes = plan["probes"]
    tasks = []
    for role in CONDITIONS:
        c = condition(role)
        config = config_to_dict(c["config"])
        progressive = fixed_method("always_progressive", True, "silent", "progressive")
        first, last = probes["progressive"]["episodes"]
        tasks += [task(["progressive", role, e], config, probes["progressive"]["namespace"], c["name"], e,
                       progressive, diagnose="raw", cpu_log=True, extract="probe_progressive")
                  for e in range(first, last)]
        precise = fixed_method("always_precise_quantized", False, "quantized", "precise", c["thresholds_us"])
        for part in ("train", "test"):
            first, last = probes["predict"][part]["episodes"]
            tasks += [task(["predict", role, part, e], config, probes["predict"][part]["namespace"], c["name"], e,
                           precise, record=True, trace=True, extract="probe_predict")
                      for e in range(first, last)]
    results = run_pool(tasks, args.workers, {"ladder": str(PROFILE_PATH)})
    run_unchanged(source)
    meta = {"plan_sha256": sha256_file(ANTECEDENT_PLAN_PATH), "run_sha256": source, "runs": len(results),
            "workers": args.workers, "wall_s": time.perf_counter() - started,
            "peak_worker_memory_mb": max(r["peak_memory_mb"] or 0 for r in results), **environment()}
    progressive = {"meta": meta, "conditions": {role: {} for role in CONDITIONS}}
    predict = {"meta": meta, "conditions": {role: {"train": [], "test": [], "left_out": {}} for role in CONDITIONS}}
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


def analyze_antecedent(plan: dict, progressive: dict, predict: dict) -> dict:
    out = {"plan_sha256": sha256_file(ANTECEDENT_PLAN_PATH), "probes_sha256": sha256_file(PROBES_PATH),
           "predict_sha256": sha256_file(PREDICT_PATH), "conditions": {}}
    rule = plan["ratio"]
    for role in CONDITIONS:
        c = condition(role)
        runs = progressive["conditions"][role]
        episodes = sorted(runs, key=int)
        medians = c["median_service_us"]
        denominator = medians["precise"] - medians["coarse"]
        waits = [runs[e]["waits_us"] for e in episodes]
        boot = ante.bootstrap_median(waits, derive_seed(*rule["seed"], c["name"]), rule["resamples"], rule["level"])
        ratio = {"median_wait_us": boot["median"], "denominator_us": denominator,
                 "ratio": boot["median"] / denominator, "low": boot["low"] / denominator,
                 "high": boot["high"] / denominator, "level": rule["level"], "episodes": boot["episodes"],
                 "waits": boot["values"], "band": rule["band"]}
        ratio["verdict"] = (ante.band_verdict(ratio["low"], ratio["high"], tuple(rule["band"]))
                            if boot["values"] >= rule["min_values"] else "insufficient precision")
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
        prediction = ante.predictability(predict["conditions"][role]["train"], predict["conditions"][role]["test"],
                                         plan["predictability"]["penalty"], plan["predictability"]["margin"],
                                         plan["predictability"]["level"], plan["predictability"]["min_class"],
                                         plan["predictability"]["min_episodes"])
        prediction["left_out"] = predict["conditions"][role]["left_out"]
        prediction["train_decisions"] = len(predict["conditions"][role]["train"])
        parts = {"ratio": ratio["verdict"], "predictability": prediction["verdict"], "crowding": crowding["verdict"]}
        out["conditions"][role] = {
            "name": c["name"], "ratio": ratio, "predictability": prediction, "crowding": crowding,
            "original_definitions": {
                "q": refined / (refined + coarse) if refined + coarse else None, "refined_on_air": refined,
                "coarse_on_air": coarse, "progressive_outcomes": outcomes,
                "refine_service_us": {"mean": ordered_sum(refines) / len(refines) if refines else None,
                                      "median": ante.upper_median(refines) if refines else None, "n": len(refines)},
                "precise_median_us": medians["precise"],
                "service_tails_us": {path: {p: ante.upper_median([runs[e]["service_tails_us"][path][p]
                                                                  for e in episodes])
                                            for p in ("p50", "p90", "p99")} for path in ("fast", "refine", "precise")},
                "skipped_cpu": sum(runs[e]["skipped_cpu"] for e in episodes)},
            "parts": parts, "antecedent": ante.combine(parts)}
    return out


def command_antecedent_analyze(args: argparse.Namespace) -> int:
    plan = read_json(ANTECEDENT_PLAN_PATH)
    check_antecedent_plan(plan)
    result = analyze_antecedent(plan, lp.read_gz(PROBES_PATH), lp.read_gz(PREDICT_PATH))
    out = Path(getattr(args, "antecedent_out", None) or ANTECEDENT_PATH)
    write_json(out, result)
    for role, entry in result["conditions"].items():
        print(f"{entry['name']}: ratio {entry['ratio']['ratio']:.3f} [{entry['ratio']['low']:.3f}, "
              f"{entry['ratio']['high']:.3f}] {entry['parts']['ratio']}; message Brier gain "
              f"{entry['predictability']['contrasts']['message']['mean']:.5f} {entry['parts']['predictability']}; "
              f"crowded share {entry['crowding']['share']['mean']:.4f} {entry['parts']['crowding']} -> "
              f"{entry['antecedent']}")
    print(f"-> {out}")
    return 0


def register(commands) -> None:
    parser = commands.add_parser("antecedent-plan", help="write the executable test of H2's antecedent")
    parser.add_argument("--out", default=str(ANTECEDENT_PLAN_PATH))
    parser.set_defaults(run=command_antecedent_plan)
    parser = commands.add_parser("antecedent", help="run the fixed-action probes of H2's antecedent and read them")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.set_defaults(run=command_antecedent)
    parser = commands.add_parser("antecedent-analyze", help="read H2's antecedent from the committed probes")
    parser.add_argument("--antecedent-out", default=str(ANTECEDENT_PATH))
    parser.set_defaults(run=command_antecedent_analyze)
