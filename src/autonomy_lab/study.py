"""STUDY-001 command line: calibration, tuning, frozen held-out runs, analysis and report artefacts.

Stages and where their evidence goes:

* ``calibrate`` / ``remeasure`` measure the sensing paths (studies/study_001/calibration).
* ``tune`` evaluates every arm's candidate settings, twelve at most, on calibration episodes and keeps
  the best mean cost; ``pilot`` runs the tuned arms on fresh calibration episodes to estimate the
  spread of paired differences, the episodes needed and the local cost per episode.
* ``freeze`` writes protocol.json from those files; commit it before ``heldout`` runs. ``heldout``
  refuses to start unless the protocol is committed unchanged and records the freezing commit.
* ``analyze`` recomputes the tables from the stored episodes; ``validate-image`` replays a sample
  with estimators on rendered frames; ``trace`` keeps one episode's events; ``offline`` is a small
  replay for a quick check.

Calibration and held-out scenarios come from the namespaces ``calibration`` and ``heldout``; every
random stream is derived from its namespace path with SHA-256, so the two never share draws.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from . import calibration, stats
from .enumeration import Action
from .fleet import FleetConfig, Method, Policy, Traffic, make_scenario, run_episode

STUDY_DIR = Path("studies") / "study_001"
PROFILE_PATH = STUDY_DIR / "calibration" / "profile.json"
NEVER = 10 ** 9
BASE = FleetConfig(groups=3, ticks=400, warmup_ticks=50)
CONDITIONS = {
    "light": {"traffic": {"kind": "poisson", "load": 0.10}},
    "periodic": {"traffic": {"kind": "periodic", "load": 0.35}},
    "poisson": {"traffic": {"kind": "poisson", "load": 0.35}},
    "bursty": {"traffic": {"kind": "bursty", "load": 0.35}},
    "saturated": {"traffic": {"kind": "poisson", "load": 0.65}},
    "slow_cpu": {"traffic": {"kind": "poisson", "load": 0.35}, "cpu_scale": 8.0},
}
ARMS = ("r0_silent", "r0_filler", "r0_quantized", "r0_task", "r0_oracle",
        "r1_silent", "r1_filler", "r1_quantized", "r1_task", "r1_oracle")
PRIMARY = {"exclusive": ("r0_silent", "r0_quantized"), "progressive": ("r1_silent", "r1_quantized")}
HISTORY_THRESHOLDS = (0, 300, 600, 1000, 1500, 2000, 3000, 4500, 6000, 9000, 15000, NEVER)
QUANTIZER_SETS = ((250, 1000, 4000), (500, 2000, 5000), (1000, 3000, 8000))
TASK_MARGINS = (-NEVER, -400, -200, 0, 200, 400, 800, 1500, 3000, 6000, 12000, NEVER)
DELTA_J = 0.05


def write_json(path: Path, document: object, *, records_key: str | None = None) -> None:
    """Write JSON with sorted keys; a long record list goes one record per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if records_key is None:
        text = json.dumps(document, sort_keys=True, indent=1) + "\n"
    else:
        head = {key: value for key, value in document.items() if key != records_key}
        rows = ",\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in document[records_key])
        text = json.dumps(head, sort_keys=True, indent=1)[:-2] + f',\n "{records_key}": [\n{rows}\n ]\n}}\n'
    path.write_text(text, encoding="utf-8", newline="\n")


def read_json(path: Path) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- conditions, arms and their candidate settings ---------------------------------------------


def config_for(condition: str, base: FleetConfig = BASE) -> FleetConfig:
    spec = CONDITIONS[condition]
    return replace(base, traffic=Traffic(**spec["traffic"]), cpu_scale=spec.get("cpu_scale", 1.0))


def candidates(arm: str) -> list[Method]:
    """Every arm gets at most twelve settings: the same tuning budget."""
    progressive = arm.startswith("r1")
    low = Action.PROGRESSIVE if progressive else Action.FAST
    kind = arm.split("_", 1)[1]
    if kind in ("silent", "filler"):
        feedback = "silent" if kind == "silent" else "uninformative"
        return [Method(arm, progressive, feedback, Policy("history", threshold=t, low=low)) for t in HISTORY_THRESHOLDS]
    if kind == "quantized":
        return [Method(arm, progressive, "quantized", Policy("quantized", threshold=k, low=low), thresholds_us=s)
                for s in QUANTIZER_SETS for k in range(4)]
    if kind == "task":
        return [Method(arm, progressive, "task", Policy("coder", low=low), margin_us=m) for m in TASK_MARGINS]
    if kind == "oracle":
        return [Method(arm, progressive, "silent", Policy("oracle", threshold=t, low=low), oracle=True)
                for t in HISTORY_THRESHOLDS]
    raise ValueError(f"unknown arm {arm!r}")


def method_from_dict(data: dict) -> Method:
    policy = data["policy"]
    return Method(data["name"], data["progressive"], data["feedback"],
                  Policy(policy["kind"], policy["threshold"], Action(policy["low"]), Action(policy["high"]),
                         policy["alpha"]),
                  tuple(data["thresholds_us"]), data["margin_us"], data["oracle"])


# --- running episodes in parallel ----------------------------------------------------------------

_PROFILE = None


def _init(profile_path: str) -> None:
    global _PROFILE
    _PROFILE = calibration.ServiceProfile(read_json(Path(profile_path)))


def _peak_memory_mb() -> float | None:
    """Peak resident memory of this process, where the platform reports it."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]
            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            process = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb)
            return counters.PeakWorkingSetSize / 2 ** 20
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except Exception:  # noqa: BLE001 - memory is informative, never essential
        return None


def compact(result, method: dict, namespace: str, extra: dict | None = None) -> dict:
    record = {"condition": result.condition, "namespace": namespace, "episode": result.episode,
              "arm": method["name"], "cost": result.cost, "group_costs": list(result.group_costs),
              "metrics": result.metrics, "counts": result.counts, "ledger": result.ledger}
    record.update(extra or {})
    return record


def _run(task: tuple) -> dict:
    condition, namespace, episode, method, fidelity, extra = task
    started = time.perf_counter()
    config = config_for(condition)
    scenario = make_scenario(config, namespace, condition, episode)
    result = run_episode(config, scenario, method_from_dict(method), _PROFILE, fidelity=fidelity)
    record = compact(result, method, namespace, extra)
    record["wall_s"] = time.perf_counter() - started
    record["peak_memory_mb"] = _peak_memory_mb()
    return record


def run_tasks(tasks: list[tuple], workers: int, profile_path: Path = PROFILE_PATH) -> list[dict]:
    if workers <= 1:
        _init(str(profile_path))
        return [_run(task) for task in tasks]
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, initializer=_init, initargs=(str(profile_path),)) as pool:
        return pool.map(_run, tasks, chunksize=max(1, len(tasks) // (workers * 8)))


# --- stages ----------------------------------------------------------------------------------------


def command_calibrate(args: argparse.Namespace) -> int:
    out = Path(args.out)
    started = time.perf_counter()
    profile = calibration.campaign(args.frames_per_bin)
    measured = time.perf_counter() - started
    remeasured = calibration.campaign(args.frames_per_bin)
    buffer = calibration.send_buffer_trials(args.send_buffer_trials)
    write_json(out / "profile.json", profile, records_key="records")
    summary = {
        "profile_version": profile["version"],
        "frames_per_bin": args.frames_per_bin,
        "measurement_wall_s": round(measured, 1),
        "environment": profile["environment"],
        "bins": calibration.summarise(profile),
        "remeasurement": calibration.compare(profile, remeasured),
        "remeasured_version": remeasured["version"],
        "send_buffer": buffer,
    }
    write_json(out / "summary.json", summary)
    print(f"profile {profile['version']} with {len(profile['records'])} frames in {measured:.1f} s -> {out}")
    return 0


def command_remeasure(args: argparse.Namespace) -> int:
    profile = read_json(Path(args.profile))
    per_bin = len(profile["records"]) // len(profile["bins"])
    again = calibration.campaign(per_bin, profile["namespace"])
    print(json.dumps(calibration.compare(profile, again), sort_keys=True, indent=1))
    return 0


def tune(conditions: list[str], episodes: int, workers: int) -> dict:
    tasks = []
    for condition in conditions:
        for arm in ARMS:
            for index, method in enumerate(candidates(arm)):
                for episode in range(episodes):
                    tasks.append((condition, "calibration", episode, method.describe(), "replay",
                                  {"candidate": index}))
    started = time.perf_counter()
    results = run_tasks(tasks, workers)
    document = {"episodes": episodes, "namespace": "calibration", "budget": 12, "wall_s": time.perf_counter() - started,
                "conditions": {}}
    for condition in conditions:
        arms = {}
        for arm in ARMS:
            options = candidates(arm)
            scores = []
            for index, method in enumerate(options):
                costs = [r["cost"] for r in results if (r["condition"], r["arm"], r["candidate"]) == (condition, arm, index)]
                scores.append({"method": method.describe(), "mean_cost": sum(costs) / len(costs), "costs": costs})
            best = min(range(len(options)), key=lambda i: (scores[i]["mean_cost"], i))
            arms[arm] = {"chosen": best, "method": scores[best]["method"], "candidates": scores}
        document["conditions"][condition] = arms
    return document


def command_tune(args: argparse.Namespace) -> int:
    document = tune(args.conditions, args.episodes, args.workers)
    write_json(Path(args.out), document)
    for condition, arms in document["conditions"].items():
        print(condition, {arm: (entry["chosen"], round(entry["candidates"][entry["chosen"]]["mean_cost"], 4))
                          for arm, entry in arms.items()})
    print(f"tuned in {document['wall_s']:.0f} s -> {args.out}")
    return 0


def evaluate(arms_by_condition: dict, namespace: str, episodes: list[int], workers: int,
             fidelity: str = "replay") -> list[dict]:
    tasks = [(condition, namespace, episode, method, fidelity, None)
             for condition, arms in arms_by_condition.items() for method in arms.values() for episode in episodes]
    return run_tasks(tasks, workers)


def costs_by(records: list[dict]) -> dict:
    table: dict = {}
    for record in records:
        table.setdefault(record["condition"], {}).setdefault(record["arm"], {})[record["episode"]] = record["cost"]
    return table


def differences(table: dict) -> dict:
    """Per condition, the paired episode-level contrasts of the study."""
    out = {}
    for condition, arms in table.items():
        episodes = sorted(set.intersection(*(set(a) for a in arms.values())))
        cost = {arm: [arms[arm][e] for e in episodes] for arm in arms}
        minus = lambda a, b: [x - y for x, y in zip(cost[a], cost[b])]
        contrasts = {
            "V_exclusive": minus("r0_silent", "r0_quantized"),
            "V_progressive": minus("r1_silent", "r1_quantized"),
            "broadcast_cost_exclusive": minus("r0_filler", "r0_silent"),
            "broadcast_cost_progressive": minus("r1_filler", "r1_silent"),
            "content_gain_exclusive": minus("r0_filler", "r0_quantized"),
            "content_gain_progressive": minus("r1_filler", "r1_quantized"),
            "task_minus_quantized_exclusive": minus("r0_task", "r0_quantized"),
            "task_minus_quantized_progressive": minus("r1_task", "r1_quantized"),
            "free_queue_value_exclusive": minus("r0_silent", "r0_oracle"),
            "free_queue_value_progressive": minus("r1_silent", "r1_oracle"),
            "refinement_effect_silent": minus("r0_silent", "r1_silent"),
        }
        contrasts["interaction"] = [a - b for a, b in zip(contrasts["V_exclusive"], contrasts["V_progressive"])]
        out[condition] = {"episodes": episodes, "contrasts": contrasts}
    return out


def command_pilot(args: argparse.Namespace) -> int:
    tuning = read_json(Path(args.tuning))
    arms = {c: {arm: entry["method"] for arm, entry in a.items()} for c, a in tuning["conditions"].items()}
    episodes = list(range(1000, 1000 + args.episodes))
    started = time.perf_counter()
    records = evaluate(arms, "calibration", episodes, args.workers)
    wall = time.perf_counter() - started
    table = costs_by(records)
    contrasts = differences(table)
    summary = {}
    for condition, entry in contrasts.items():
        spreads = {name: stats.mean_interval(values).as_dict() for name, values in entry["contrasts"].items()}
        worst_sd = max(spreads[name]["sd"] for name in ("V_exclusive", "V_progressive", "interaction"))
        summary[condition] = {
            "contrasts": spreads,
            "arm_means": {arm: sum(c.values()) / len(c) for arm, c in table[condition].items()},
            "episodes_for_half_width": stats.episodes_for_half_width(max(worst_sd, 1e-9), DELTA_J / 2, cap=args.cap),
        }
    document = {"namespace": "calibration", "episodes": episodes, "wall_s": wall,
                "per_episode_arm_wall_s": sum(r["wall_s"] for r in records) / len(records),
                "peak_worker_memory_mb": max((r["peak_memory_mb"] or 0) for r in records),
                "summary": summary, "records": [{k: r[k] for k in ("condition", "episode", "arm", "cost")}
                                                for r in records]}
    write_json(Path(args.out), document, records_key="records")
    for condition, entry in summary.items():
        print(condition, "needs", entry["episodes_for_half_width"], {k: round(v["mean"], 4) for k, v in
                                                                     entry["contrasts"].items() if k in
                                                                     ("V_exclusive", "V_progressive", "interaction")})
    print(f"pilot in {wall:.0f} s -> {args.out}")
    return 0


def git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], capture_output=True, text=True, check=True).stdout.strip()


def command_freeze(args: argparse.Namespace) -> int:
    tuning_path, pilot_path = Path(args.tuning), Path(args.pilot)
    tuning, pilot = read_json(tuning_path), read_json(pilot_path)
    profile = read_json(PROFILE_PATH)
    allowed_off = {}
    for condition, entry in pilot["summary"].items():
        means = entry["arm_means"]
        allowed_off[condition] = {mode: (silent if means[silent] <= means[quantized] else quantized)
                                  for mode, (silent, quantized) in PRIMARY.items()}
    needed = max(entry["episodes_for_half_width"] for entry in pilot["summary"].values())
    protocol = {
        "schema_version": 1,
        "study": "STUDY-001",
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": "Does paid queue feedback lower the closed-loop cost J of a shared-channel fleet, with and "
                    "without same-frame progressive refinement?",
        "base_config": asdict(BASE),
        "conditions": CONDITIONS,
        "arms": {c: {arm: entry["method"] for arm, entry in a.items()} for c, a in tuning["conditions"].items()},
        "primary": {"cells": PRIMARY, "feedback_design": "quantized remaining registered airtime, 2 bits",
                    "contrasts": ["V_exclusive", "V_progressive", "interaction"],
                    "allowed_off": allowed_off},
        "metric": {"name": "J", "stage_cost": "(e_p/tol_p)^2 + (e_v/tol_v)^2 + (u/u_ref)^2, averaged over groups and "
                                              "ticks after warm-up",
                   "tol_position_mm": BASE.tol_position_mm, "tol_speed_mm_s": BASE.tol_speed_mm_s,
                   "control_ref_mm_s2": BASE.control_ref_mm_s2, "warmup_ticks": BASE.warmup_ticks,
                   "delta_J": DELTA_J,
                   "delta_J_basis": "About 0.7 mm of RMS gap error or 0.6 mm/s of RMS speed error at the pilot's "
                                    "operating point, against tolerances of 10 mm and 20 mm/s; an engineering "
                                    "reference, not a validated requirement."},
        "failures": {"group_failure": "|e_p| > 3 tol_p at any tick after warm-up, counted and kept in J",
                     "episode_failure": "an exception in a run; the episode is kept as failed and reported",
                     "timeout": "none: every episode runs its fixed horizon"},
        "episodes_per_condition": min(max(needed, args.minimum), args.cap),
        "episodes_basis": f"t interval half-width at most delta_J/2 for the worst of V_exclusive, V_progressive and "
                          f"the interaction in the pilot, at least {args.minimum}, capped at {args.cap} by the "
                          f"local budget",
        "namespaces": {"tuning": "calibration episodes 0-7", "pilot": "calibration episodes 1000+",
                       "heldout": "heldout episodes 0..n-1"},
        "seed_derivation": "SHA-256 of 'namespace/condition/episode/stream/...'; first 8 bytes as the seed",
        "interval": "two-sided 95% Student t interval of episode-level paired differences",
        "resources": {"workers": args.workers, "memory_limit_mb": args.memory_limit_mb,
                      "pilot_per_episode_arm_wall_s": pilot["per_episode_arm_wall_s"],
                      "pilot_peak_worker_memory_mb": pilot["peak_worker_memory_mb"]},
        "inputs": {"profile_version": profile["version"], "profile_sha256": sha256_file(PROFILE_PATH),
                   "tuning_sha256": sha256_file(tuning_path), "pilot_sha256": sha256_file(pilot_path)},
        "fidelity": {"batch": "replay", "validation": "image fidelity on the first episodes of each condition"},
    }
    write_json(Path(args.out), protocol)
    print(f"protocol with {protocol['episodes_per_condition']} episodes per condition -> {args.out}")
    return 0


def command_heldout(args: argparse.Namespace) -> int:
    protocol_path = Path(args.protocol)
    protocol = read_json(protocol_path)
    if not args.allow_uncommitted:
        if git("status", "--porcelain", "--", str(protocol_path), str(PROFILE_PATH)):
            raise ValueError("commit the frozen protocol and profile before running held-out episodes")
    if sha256_file(PROFILE_PATH) != protocol["inputs"]["profile_sha256"]:
        raise ValueError("the profile differs from the one the protocol froze")
    freeze_commit = git("log", "-n", "1", "--format=%H", "--", str(protocol_path))
    episodes = list(range(protocol["episodes_per_condition"]))
    started = time.perf_counter()
    records = evaluate(protocol["arms"], "heldout", episodes, args.workers)
    wall = time.perf_counter() - started
    out = Path(args.out)
    write_json(out / "episodes.json", {"protocol_sha256": sha256_file(protocol_path), "records": records},
               records_key="records")
    manifest = {"freeze_commit": freeze_commit, "head_commit": git("rev-parse", "HEAD"),
                "protocol_sha256": sha256_file(protocol_path), "profile_version": protocol["inputs"]["profile_version"],
                "episodes_per_condition": len(episodes), "runs": len(records), "workers": args.workers,
                "wall_s": wall, "peak_worker_memory_mb": max((r["peak_memory_mb"] or 0) for r in records),
                "python": platform.python_version(), "platform": platform.platform(),
                "episodes_sha256": sha256_file(out / "episodes.json")}
    write_json(out / "manifest.json", manifest)
    print(f"{len(records)} held-out runs in {wall:.0f} s -> {out}")
    return 0


def analyze(records: list[dict], protocol: dict) -> dict:
    table = costs_by(records)
    contrasts = differences(table)
    by_condition = {}
    for condition, entry in contrasts.items():
        arms = {arm: stats.mean_interval([table[condition][arm][e] for e in entry["episodes"]]).as_dict()
                for arm in table[condition]}
        intervals = {name: stats.mean_interval(values).as_dict() for name, values in entry["contrasts"].items()}
        allowed = protocol["primary"]["allowed_off"][condition]
        off = {}
        for mode, (silent, _) in PRIMARY.items():
            chosen = allowed[mode]
            off[mode] = stats.paired([table[condition][silent][e] for e in entry["episodes"]],
                                     [table[condition][chosen][e] for e in entry["episodes"]]).as_dict()
            off[mode]["chosen"] = chosen
        delta = protocol["metric"]["delta_J"]

        def verdict(interval):
            if interval["low"] > delta:
                return "meaningful gain"
            if interval["high"] < -delta:
                return "meaningful loss"
            if -delta < interval["low"] and interval["high"] < delta:
                return "equivalent within delta_J"
            if interval["low"] > 0:
                return "gain below or near delta_J"
            if interval["high"] < 0:
                return "loss below or near delta_J"
            return "undetermined"

        metrics = {}
        for record in records:
            if record["condition"] == condition:
                bucket = metrics.setdefault(record["arm"], {})
                for key in ("rms_position_mm", "rms_speed_mm_s", "rms_control_mm_s2", "mean_age_us",
                            "worst_group_cost"):
                    bucket.setdefault(key, []).append(record["metrics"][key])
                for key in ("missed_ticks", "refine_dropped", "superseded", "skipped_cpu", "precise", "progressive",
                            "fast"):
                    bucket.setdefault(key, []).append(record["counts"][key])
                bucket.setdefault("group_failures", []).append(record["metrics"]["group_failures"])
                bucket.setdefault("feedback_share", []).append(
                    record["ledger"]["feedback"] / (record["ledger"]["window_us"][1] - record["ledger"]["window_us"][0]))
        means = {arm: {k: sum(v) / len(v) for k, v in values.items()} for arm, values in metrics.items()}
        by_condition[condition] = {"episodes": len(entry["episodes"]), "arms": arms, "contrasts": intervals,
                                   "allowed_off": off,
                                   "verdicts": {name: verdict(intervals[name]) for name in intervals},
                                   "secondary_means": means}
    return {"protocol_sha256": None, "delta_J": protocol["metric"]["delta_J"], "conditions": by_condition}


def command_analyze(args: argparse.Namespace) -> int:
    protocol = read_json(Path(args.protocol))
    episodes = read_json(Path(args.episodes))
    results = analyze(episodes["records"], protocol)
    results["protocol_sha256"] = sha256_file(Path(args.protocol))
    results["episodes_sha256"] = sha256_file(Path(args.episodes))
    write_json(Path(args.out), results)
    for condition, entry in results["conditions"].items():
        c = entry["contrasts"]
        print(f"{condition:10s}", " ".join(f"{name}={c[name]['mean']:+.4f}[{c[name]['low']:+.4f},{c[name]['high']:+.4f}]"
                                          for name in ("V_exclusive", "V_progressive", "interaction")))
    return 0


def command_offline(args: argparse.Namespace) -> int:
    protocol = read_json(Path(args.protocol))
    arms = {c: {arm: m for arm, m in protocol["arms"][c].items() if arm in args.arms} for c in args.conditions}
    records = evaluate(arms, args.namespace, list(range(args.episodes)), args.workers)
    for record in sorted(records, key=lambda r: (r["condition"], r["episode"], r["arm"])):
        print(f"{record['condition']:10s} {record['episode']:3d} {record['arm']:14s} J={record['cost']:.4f}")
    return 0


def command_validate_image(args: argparse.Namespace) -> int:
    protocol = read_json(Path(args.protocol))
    arms = {c: {arm: protocol["arms"][c][arm] for arm in args.arms} for c in args.conditions}
    episodes = list(range(args.episodes))
    started = time.perf_counter()
    image = evaluate(arms, args.namespace, episodes, args.workers, "image")
    replay = evaluate(arms, args.namespace, episodes, args.workers, "replay")
    key = lambda r: (r["condition"], r["arm"], r["episode"])
    pairs = sorted(zip(sorted(image, key=key), sorted(replay, key=key)), key=lambda p: key(p[0]))
    rows = [{"condition": a["condition"], "arm": a["arm"], "episode": a["episode"], "image_cost": a["cost"],
             "replay_cost": b["cost"]} for a, b in pairs]
    by = {}
    for row in rows:
        by.setdefault((row["condition"], row["arm"]), []).append(row["image_cost"] - row["replay_cost"])
    summary = {f"{c}/{arm}": (stats.mean_interval(d).as_dict() if len(d) > 1 else {"mean": d[0]})
               for (c, arm), d in by.items()}
    write_json(Path(args.out), {"namespace": args.namespace, "episodes": episodes, "wall_s": time.perf_counter() - started,
                                "image_minus_replay": summary, "rows": rows})
    print(json.dumps(summary, indent=1)[:2000])
    return 0


def command_trace(args: argparse.Namespace) -> int:
    protocol = read_json(Path(args.protocol))
    profile = calibration.ServiceProfile(read_json(PROFILE_PATH))
    config = config_for(args.condition)
    scenario = make_scenario(config, args.namespace, args.condition, args.episode)
    traces = {}
    for arm in args.arms:
        result = run_episode(config, scenario, method_from_dict(protocol["arms"][args.condition][arm]), profile,
                             trace=True)
        traces[arm] = {"cost": result.cost, "group_costs": list(result.group_costs), "counts": result.counts,
                       "trace": result.trace}
    write_json(Path(args.out), {"condition": args.condition, "namespace": args.namespace, "episode": args.episode,
                                "arms": traces})
    print({arm: round(t["cost"], 4) for arm, t in traces.items()})
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    calibrate = commands.add_parser("calibrate", help="measure the sensing paths and write the service profile")
    calibrate.add_argument("--frames-per-bin", type=int, default=40)
    calibrate.add_argument("--send-buffer-trials", type=int, default=200)
    calibrate.add_argument("--out", default=str(STUDY_DIR / "calibration"))
    calibrate.set_defaults(run=command_calibrate)
    remeasure = commands.add_parser("remeasure", help="measure the profile's frames again and compare")
    remeasure.add_argument("--profile", default=str(PROFILE_PATH))
    remeasure.set_defaults(run=command_remeasure)

    def add_workers(sub):
        sub.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))

    tune_parser = commands.add_parser("tune", help="pick each arm's setting on calibration episodes")
    tune_parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    tune_parser.add_argument("--episodes", type=int, default=8)
    tune_parser.add_argument("--out", default=str(STUDY_DIR / "tuning.json"))
    add_workers(tune_parser)
    tune_parser.set_defaults(run=command_tune)
    pilot = commands.add_parser("pilot", help="run tuned arms on fresh calibration episodes")
    pilot.add_argument("--tuning", default=str(STUDY_DIR / "tuning.json"))
    pilot.add_argument("--episodes", type=int, default=16)
    pilot.add_argument("--cap", type=int, default=80)
    pilot.add_argument("--out", default=str(STUDY_DIR / "pilot.json"))
    add_workers(pilot)
    pilot.set_defaults(run=command_pilot)
    freeze = commands.add_parser("freeze", help="write the protocol to commit before held-out runs")
    freeze.add_argument("--tuning", default=str(STUDY_DIR / "tuning.json"))
    freeze.add_argument("--pilot", default=str(STUDY_DIR / "pilot.json"))
    freeze.add_argument("--minimum", type=int, default=30)
    freeze.add_argument("--cap", type=int, default=80)
    freeze.add_argument("--memory-limit-mb", type=int, default=4096)
    freeze.add_argument("--out", default=str(STUDY_DIR / "protocol.json"))
    add_workers(freeze)
    freeze.set_defaults(run=command_freeze)
    heldout = commands.add_parser("heldout", help="run the frozen protocol on held-out episodes")
    heldout.add_argument("--protocol", default=str(STUDY_DIR / "protocol.json"))
    heldout.add_argument("--out", default=str(STUDY_DIR / "heldout"))
    heldout.add_argument("--allow-uncommitted", action="store_true", help="for tests only")
    add_workers(heldout)
    heldout.set_defaults(run=command_heldout)
    analyze_parser = commands.add_parser("analyze", help="recompute the result tables from stored episodes")
    analyze_parser.add_argument("--protocol", default=str(STUDY_DIR / "protocol.json"))
    analyze_parser.add_argument("--episodes", default=str(STUDY_DIR / "heldout" / "episodes.json"))
    analyze_parser.add_argument("--out", default=str(STUDY_DIR / "results.json"))
    analyze_parser.set_defaults(run=command_analyze)
    offline = commands.add_parser("offline", help="a small replay of a few arms and episodes")
    offline.add_argument("--protocol", default=str(STUDY_DIR / "protocol.json"))
    offline.add_argument("--conditions", nargs="+", default=["poisson"])
    offline.add_argument("--arms", nargs="+", default=["r0_silent", "r0_quantized", "r1_silent", "r1_quantized"])
    offline.add_argument("--episodes", type=int, default=2)
    offline.add_argument("--namespace", default="heldout")
    add_workers(offline)
    offline.set_defaults(run=command_offline)
    validate = commands.add_parser("validate-image", help="compare image fidelity with replay on a sample")
    validate.add_argument("--protocol", default=str(STUDY_DIR / "protocol.json"))
    validate.add_argument("--conditions", nargs="+", default=["poisson", "bursty"])
    validate.add_argument("--arms", nargs="+", default=["r0_silent", "r0_quantized", "r1_silent", "r1_quantized"])
    validate.add_argument("--episodes", type=int, default=3)
    validate.add_argument("--namespace", default="heldout")
    validate.add_argument("--out", default=str(STUDY_DIR / "validation" / "image_fidelity.json"))
    add_workers(validate)
    validate.set_defaults(run=command_validate_image)
    trace = commands.add_parser("trace", help="keep the full event trace of one episode for chosen arms")
    trace.add_argument("--protocol", default=str(STUDY_DIR / "protocol.json"))
    trace.add_argument("--condition", default="bursty")
    trace.add_argument("--episode", type=int, default=0)
    trace.add_argument("--namespace", default="heldout")
    trace.add_argument("--arms", nargs="+", default=["r1_silent", "r1_quantized"])
    trace.add_argument("--out", default=str(STUDY_DIR / "trace" / "trace.json"))
    trace.set_defaults(run=command_trace)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
