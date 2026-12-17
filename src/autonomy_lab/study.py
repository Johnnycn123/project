"""STUDY-001 command line: calibration, tuning, frozen held-out runs, analysis and report artefacts.

Stages and where their evidence goes:

* ``calibrate`` / ``remeasure`` measure the sensing paths (studies/study_001/calibration).
* ``tune`` evaluates every arm's candidate settings, twelve at most, on calibration episodes and keeps
  the best mean cost; ``pilot`` runs the tuned arms on fresh calibration episodes to estimate the
  spread of paired differences, the episodes needed and the local cost per episode.
* ``freeze`` writes protocol.json from those files, with the configuration, the planned runs and a
  digest of the package source; commit it before ``heldout`` runs. ``heldout`` refuses to start
  unless the protocol, profile and code are committed and the code is the code the protocol froze;
  it runs the protocol's configuration, not this module's constants, and keeps failed runs.
* ``analyze`` recomputes the tables from the stored episodes after checking them against the
  protocol: a fingerprint that differs, or a planned run that is missing, repeated, added or run with
  another namespace, run, method or configuration, stops it without output. Failed runs are allowed
  but marked: their episodes leave every paired contrast of the condition, which is then reported as
  incomplete. ``validate-image`` replays a sample with estimators on rendered frames; ``trace``
  keeps one episode's events; ``offline`` is a small replay for a quick check.

Calibration and held-out scenarios come from the namespaces ``calibration`` and ``heldout``; every
random stream is derived from its namespace path with SHA-256, so the two never share draws.

Held-out episodes are whole-batch output and go to runs/study_001/heldout, outside version control;
a copy of their manifest, whose outcomes digest lets a rebuild be compared exactly, is kept under
studies/study_001 with the protocol, tuning, pilot, results and the trace extract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import platform
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from . import calibration, stats, svgplot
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


def digest(document: object) -> str:
    """SHA-256 of a JSON value in canonical form: sorted keys, no spaces, tuples as lists."""
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def source_digest(directory: Path | None = None) -> str:
    """SHA-256 over the package's Python files, by name and content with LF line ends.

    The protocol stores it at freezing; held-out runs refuse to start, and analysis refuses their
    episodes, when the code that runs them is not the code that was frozen.
    """
    directory = Path(__file__).resolve().parent if directory is None else Path(directory)
    hasher = hashlib.sha256()
    for path in sorted(directory.glob("*.py")):
        hasher.update(path.name.encode("utf-8") + b"\0")
        hasher.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return hasher.hexdigest()


# --- conditions, arms and their candidate settings ---------------------------------------------


def condition_config(base: FleetConfig, spec: dict) -> FleetConfig:
    """A condition changes only its declared factors of the base configuration."""
    return replace(base, traffic=replace(base.traffic, **spec["traffic"]), cpu_scale=spec.get("cpu_scale", 1.0))


def config_for(condition: str, base: FleetConfig = BASE) -> FleetConfig:
    """This module's configuration of a condition; tuning and the pilot use it, and freezing stores it."""
    return condition_config(base, CONDITIONS[condition])


def config_to_dict(config: FleetConfig) -> dict:
    """The configuration as plain JSON values, the form protocols, tasks and digests use."""
    return json.loads(json.dumps(asdict(config)))


def config_from_dict(data: dict) -> FleetConfig:
    try:
        fields = dict(data)
        fields["traffic"] = Traffic(**fields["traffic"])
        fields["takt_gains"] = tuple(fields["takt_gains"])
        fields["zone_mm"] = tuple(fields["zone_mm"])
        fields["light_mix"] = tuple((name, share) for name, share in fields["light_mix"])
        return FleetConfig(**fields)
    except (KeyError, TypeError) as error:
        raise ValueError(f"the configuration does not fit this code's FleetConfig: {error}") from error


def config_from(protocol: dict, condition: str) -> FleetConfig:
    """The frozen configuration of one condition, built from the protocol rather than from this module."""
    return condition_config(config_from_dict(protocol["base_config"]), protocol["conditions"][condition])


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
                         policy["alpha"], tuple(policy.get("fast_keys", ())), tuple(policy.get("cuts_us", ())),
                         policy.get("split", ""),
                         tuple((name, tuple(cuts)) for name, cuts in policy.get("history_cuts", ())),
                         tuple((key, action) for key, action in policy.get("actions", ())),
                         tuple((name, intercept, tuple((token, weight) for token, weight in table))
                               for name, intercept, table in policy.get("weights", ())),
                         tuple(policy.get("interactions", ()))),
                  tuple(data["thresholds_us"]), data["margin_us"], data["oracle"],
                  tuple(data["calendar"]) if data.get("calendar") else ())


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
            # Explicit signatures: with the defaults a 64-bit process handle is truncated and the call fails.
            kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return None
            return counters.PeakWorkingSetSize / 2 ** 20
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2 ** 20 if sys.platform == "darwin" else peak / 1024
    except Exception:  # noqa: BLE001 - memory is informative, never essential
        return None


def task(config: FleetConfig, condition: str, namespace: str, episode: int, method: dict,
         fidelity: str = "replay", extra: dict | None = None) -> dict:
    """One run: the configuration travels with the task, so workers never read this module's constants."""
    return {"config": config_to_dict(config), "condition": condition, "namespace": namespace, "episode": episode,
            "method": method, "fidelity": fidelity, "extra": dict(extra or {})}


def _run(task: dict) -> dict:
    """Run one episode. An exception or a non-finite cost is kept as a failed run, never dropped."""
    started = time.perf_counter()
    method = task["method"]
    record = {"condition": task["condition"], "namespace": task["namespace"], "episode": task["episode"],
              "arm": method.get("name"), "method_sha256": digest(method), "config_sha256": digest(task["config"]),
              **task["extra"]}
    try:
        config = config_from_dict(task["config"])
        scenario = make_scenario(config, task["namespace"], task["condition"], task["episode"])
        result = run_episode(config, scenario, method_from_dict(method), _PROFILE, fidelity=task["fidelity"])
        if not math.isfinite(result.cost):
            raise ArithmeticError(f"non-finite cost {result.cost}")
        record.update(status="ok", cost=result.cost, group_costs=list(result.group_costs), metrics=result.metrics,
                      counts=result.counts, ledger=result.ledger)
    except Exception as error:  # noqa: BLE001 - the run is recorded as failed and reported
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
    record["wall_s"] = time.perf_counter() - started
    record["peak_memory_mb"] = _peak_memory_mb()
    return record


def run_tasks(tasks: list[dict], workers: int, profile_path: Path = PROFILE_PATH) -> list[dict]:
    if workers <= 1:
        _init(str(profile_path))
        return [_run(task) for task in tasks]
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, initializer=_init, initargs=(str(profile_path),)) as pool:
        return pool.map(_run, tasks, chunksize=max(1, len(tasks) // (workers * 8)))


OUTCOME_FIELDS = ("condition", "namespace", "arm", "episode", "status", "method_sha256", "config_sha256", "cost",
                  "group_costs", "metrics", "counts", "ledger", "error")


def outcomes_digest(records: list[dict]) -> str:
    """Digest of what the runs produced, without wall time, memory, run id or record order, so a rerun of
    the same protocol and code can be compared with the stored episodes exactly."""
    rows = sorted(({key: record.get(key) for key in OUTCOME_FIELDS} for record in records),
                  key=lambda row: (str(row["condition"]), str(row["arm"]), str(row["episode"])))
    return digest(rows)


def unchanged(source: str) -> None:
    """A stage takes the code digest when it starts; edits during the run would make that digest a lie."""
    if source_digest() != source:
        raise ValueError("the package source changed while the runs were executing; run the stage again")


def require_ok(records: list[dict], stage: str) -> list[dict]:
    """Stages before the frozen protocol have no failure rule: any failed run stops them."""
    failed = [r for r in records if r["status"] != "ok"]
    if failed:
        first = failed[0]
        raise ValueError(f"{len(failed)} {stage} runs failed; first {first['condition']}/{first['arm']}/episode "
                         f"{first['episode']}: {first['error']}")
    return records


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
    source = source_digest()
    tasks = []
    for condition in conditions:
        for arm in ARMS:
            for index, method in enumerate(candidates(arm)):
                for episode in range(episodes):
                    tasks.append(task(config_for(condition), condition, "calibration", episode, method.describe(),
                                      extra={"candidate": index}))
    started = time.perf_counter()
    results = require_ok(run_tasks(tasks, workers), "tuning")
    unchanged(source)
    document = {"episodes": episodes, "namespace": "calibration", "budget": 12, "wall_s": time.perf_counter() - started,
                "source_sha256": source, "conditions": {}}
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
             fidelity: str = "replay", configs: dict | None = None, extra: dict | None = None,
             profile_path: Path = PROFILE_PATH) -> list[dict]:
    """Run every arm on every episode; ``configs`` maps a condition to its configuration (default: this
    module's), so held-out runs can use the frozen protocol's."""
    configs = configs or {condition: config_for(condition) for condition in arms_by_condition}
    tasks = [task(configs[condition], condition, namespace, episode, method, fidelity, extra)
             for condition, arms in arms_by_condition.items() for method in arms.values() for episode in episodes]
    return run_tasks(tasks, workers, profile_path)


def costs_by(records: list[dict]) -> dict:
    """condition -> arm -> episode -> J from successful runs; a repeated run is an error, never a replacement."""
    table: dict = {}
    for record in records:
        key = (record["condition"], record["arm"], record["episode"])
        if record["status"] != "ok":
            raise ValueError(f"run {key} failed and has no cost: {record.get('error')}")
        arms = table.setdefault(record["condition"], {}).setdefault(record["arm"], {})
        if record["episode"] in arms:
            raise ValueError(f"run {key} appears more than once")
        arms[record["episode"]] = record["cost"]
    return table


def differences(table: dict, episodes: list[int]) -> dict:
    """Per condition, the paired episode-level contrasts of the study over exactly ``episodes``.

    Every arm must have run every one of those episodes and no other: a missing or extra run is an
    error, so a lost row can never shrink the paired sample of the other arms unnoticed.
    """
    out = {}
    episodes = sorted(episodes)
    for condition, arms in table.items():
        if set(arms) != set(ARMS):
            raise ValueError(f"{condition}: arms {sorted(set(arms) ^ set(ARMS))} differ from the study's")
        for arm, runs in arms.items():
            if set(runs) != set(episodes):
                raise ValueError(f"{condition}/{arm}: episodes {sorted(set(runs) ^ set(episodes))[:5]} are missing "
                                 f"or not planned")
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
    source = source_digest()
    started = time.perf_counter()
    records = require_ok(evaluate(arms, "calibration", episodes, args.workers), "pilot")
    unchanged(source)
    wall = time.perf_counter() - started
    table = costs_by(records)
    contrasts = differences(table, episodes)
    summary = {}
    for condition, entry in contrasts.items():
        spreads = {name: stats.mean_interval(values).as_dict() for name, values in entry["contrasts"].items()}
        worst_sd = max(spreads[name]["sd"] for name in ("V_exclusive", "V_progressive", "interaction"))
        summary[condition] = {
            "contrasts": spreads,
            "arm_means": {arm: sum(c.values()) / len(c) for arm, c in table[condition].items()},
            "episodes_for_half_width": stats.episodes_for_half_width(max(worst_sd, 1e-9), DELTA_J / 2, cap=args.cap),
        }
    document = {"namespace": "calibration", "episodes": episodes, "wall_s": wall, "source_sha256": source,
                "tuning_sha256": sha256_file(Path(args.tuning)),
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


def _describe_method(method: dict) -> str:
    policy = method["policy"]
    if policy["kind"] == "history":
        rule = ("always precise" if policy["threshold"] <= 0 else f"{policy['low']} unless the smoothed grant delay "
                f"reaches {policy['threshold']} us" if policy["threshold"] < NEVER else f"always {policy['low']}")
    elif policy["kind"] == "quantized":
        rule = (f"code thresholds {method['thresholds_us']} us, broadcast; always precise" if policy["threshold"] <= 0
                else f"code thresholds {method['thresholds_us']} us; precise when the symbol is at least "
                     f"{policy['threshold']:g}, else {policy['low']}")
    elif policy["kind"] == "coder":
        margin = method["margin_us"]
        rule = ("follow the recommendation; always precise" if margin <= -NEVER else
                f"follow the recommendation, margin {margin} us" if margin < NEVER else
                f"follow the recommendation; never precise")
    elif policy["kind"] == "oracle":
        rule = ("always precise" if policy["threshold"] <= 0 else f"{policy['low']} unless the true queue reaches "
                f"{policy['threshold']} us" if policy["threshold"] < NEVER else f"always {policy['low']}")
    else:
        rule = f"always {policy['low']}"
    return rule + "; dark images always precise"


def protocol_markdown(protocol: dict, path: str) -> str:
    """A readable rendering of protocol.json, generated from the same data."""
    lines = [
        "# STUDY-001 冻结协议",
        "",
        f"本文件由 `tools/run_study.py freeze` 从 [`{path}`](../../{path}) 生成，二者内容一致。冻结时间 "
        f"{protocol['frozen_at_utc']}。提交本文件和配置后才运行留出回合，留出清单记录冻结提交。",
        "",
        "## 问题与主比较",
        "",
        "多组引导车与跟随车共享一条半双工信道。比较在相同外生场景下，允许付费的队列反馈与否、允许同帧渐进精化与否，"
        "对闭环代价 J 的影响。主比较的反馈设计为两比特的已登记剩余空口时间量化码；对照为等长、同机会的无信息帧，"
        "以及同字母表、同机会、同调参预算的任务代价编码。免费全队列臂只作参考，是唯一读取队列的臂。",
        "",
        "| 对照 | 定义（回合级配对差，正值有利于后者） |",
        "| --- | --- |",
        "| V（互斥） | J(r0 静默) − J(r0 量化反馈) |",
        "| V（渐进） | J(r1 静默) − J(r1 量化反馈) |",
        "| 交互差 I | V（互斥） − V（渐进） |",
        "| 广播代价 | J(无信息帧) − J(静默) |",
        "| 内容收益 | J(无信息帧) − J(量化反馈) |",
        "| 任务编码对量化 | J(任务编码) − J(量化反馈) |",
        "| 免费队列价值 | J(静默) − J(免费全队列) |",
        "",
        "## 主指标与判读",
        "",
        f"每拍代价为 (e_p/{protocol['metric']['tol_position_mm']:g} mm)² + (e_v/{protocol['metric']['tol_speed_mm_s']:g} mm/s)² "
        f"+ (u/{protocol['metric']['control_ref_mm_s2']:g} mm/s²)²，对各组和预热 {protocol['metric']['warmup_ticks']} 拍之后的"
        f"控制拍取平均。最小有意义差异 δ_J = {protocol['metric']['delta_J']}：{protocol['metric']['delta_J_basis']}",
        "",
        f"区间：{protocol['interval']}。各工况的独立留出回合数见工况表，依据：{protocol['episodes_basis']}。判读：区间下界高于 δ_J 为有意义收益，上界低于 −δ_J 为有意义损失，"
        "整段落在 ±δ_J 内为等效，其余按方向记为不足 δ_J 或未定。",
        "",
        f"失败口径：组失败指{protocol['failures']['group_failure']}；回合失败指{protocol['failures']['episode_failure']}；"
        f"超时：{protocol['failures']['timeout']}。",
        "",
        f"完整性：{protocol['integrity']}。",
        "",
        "## 工况",
        "",
        "| 工况 | 背景业务 | 负载 | 计算耗时倍数 | 留出回合 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    first = protocol["heldout"]["first_episode"]
    for name, spec in protocol["conditions"].items():
        count = protocol["episodes_per_condition"][name]
        lines.append(f"| {name} | {spec['traffic']['kind']} | {spec['traffic']['load']} | {spec.get('cpu_scale', 1.0):g} "
                     f"| {count}（第 {first} 至 {first + count - 1} 回合） |")
    base = protocol["base_config"]
    lines += [
        "",
        f"共同设定：{base['groups']} 组，控制周期 {base['period_us']} µs，每回合 {base['ticks']} 拍；信道 "
        f"{base['rate_bits_per_us']} bit/µs，每帧固定开销 {base['overhead_us']} µs，头部 {base['header_bytes']} 字节；"
        f"引导车速度 {base['speed_mm_s']:g} mm/s，跟随间距 {base['gap_mm']:g} mm，加速度扰动 {base['disturbance_mm_s2']:g} mm/s²"
        f"（逐拍相关系数 {base['disturbance_rho']}）。慢 CPU 工况按倍数放大实测服务时间，属灵敏度检验，不是本机测量。",
        "",
        "## 各臂冻结的设定",
        "",
        "| 工况 | 臂 | 冻结的规则 |",
        "| --- | --- | --- |",
    ]
    for condition, arms in protocol["arms"].items():
        for arm, method in arms.items():
            lines.append(f"| {condition} | {arm} | {_describe_method(method)} |")
    lines += [
        "",
        "可关闭反馈时各工况的设计期选择（依校准验证回合）：",
        "",
        "| 工况 | 互斥 | 渐进 |",
        "| --- | --- | --- |",
    ]
    for condition, choice in protocol["primary"]["allowed_off"].items():
        lines.append(f"| {condition} | {choice['exclusive']} | {choice['progressive']} |")
    inputs, resources = protocol["inputs"], protocol["resources"]
    lines += [
        "",
        "## 种子、输入与资源",
        "",
        f"命名空间：调参用 {protocol['namespaces']['tuning']}，验证用 {protocol['namespaces']['pilot']}，留出用 "
        f"{protocol['namespaces']['heldout']}。种子派生：{protocol['seed_derivation']}。",
        "",
        f"输入指纹：服务轮廓版本 `{inputs['profile_version']}`，SHA-256 `{inputs['profile_sha256']}`；调参记录 "
        f"`{inputs['tuning_sha256']}`；验证记录 `{inputs['pilot_sha256']}`；包源码摘要 `{inputs['source_sha256']}`"
        f"（冻结时的代码提交 `{inputs['source_commit']}`）。留出回合用命名空间 `{protocol['heldout']['namespace']}`，"
        f"回合编号见工况表，{protocol['heldout']['fidelity']} 保真度。",
        "",
        f"本机资源：{resources['workers']} 个工作进程，内存上限 {resources['memory_limit_mb']} MB；验证阶段每臂每回合约 "
        f"{resources['pilot_per_episode_arm_wall_s']:.2f} s，单进程峰值约 {resources['pilot_peak_worker_memory_mb']:.0f} MB。"
        f"留出共 {resources['heldout_runs']} 次运行，预计墙钟约 {resources['heldout_wall_estimate_s'] / 60:.0f} 分钟。"
        f"批量运行采用 {protocol['fidelity']['batch']} 保真度，验证用 {protocol['fidelity']['validation']}。",
        "",
    ]
    return "\n".join(lines)


def command_freeze(args: argparse.Namespace) -> int:
    tuning_path, pilot_path, profile_path = Path(args.tuning), Path(args.pilot), Path(args.profile)
    tuning, pilot = read_json(tuning_path), read_json(pilot_path)
    profile = read_json(profile_path)
    if args.allow_uncommitted:
        source_commit = None
    else:
        if git("status", "--porcelain", "--", "src", "tools", str(profile_path), str(tuning_path), str(pilot_path)):
            raise ValueError("commit the code, the profile, the tuning and the pilot before freezing")
        source_commit = git("rev-parse", "HEAD")
    if pilot.get("tuning_sha256") != sha256_file(tuning_path):
        raise ValueError("the pilot ran other tuned settings than the tuning file holds")
    allowed_off = {}
    for condition, entry in pilot["summary"].items():
        means = entry["arm_means"]
        allowed_off[condition] = {mode: (silent if means[silent] <= means[quantized] else quantized)
                                  for mode, (silent, quantized) in PRIMARY.items()}
    episodes = {}
    for condition, entry in pilot["summary"].items():
        worst = max(entry["contrasts"][name]["sd"] for name in ("V_exclusive", "V_progressive", "interaction"))
        episodes[condition] = max(args.minimum,
                                  stats.episodes_for_half_width(max(worst, 1e-9), DELTA_J / 2, cap=args.cap))
    runs = sum(episodes.values()) * len(ARMS)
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
                     "episode_failure": "an exception or a non-finite J in a run: the run is stored as failed with "
                                        "its error, its episode leaves every paired contrast of that condition, the "
                                        "planned, complete and failed counts are reported, and every verdict of "
                                        "that condition reads incomplete",
                     "timeout": "none: every episode runs its fixed horizon"},
        "integrity": "analysis stops without output when the episodes name another protocol or code digest, when "
                     "a planned (condition, arm, episode) run is missing, repeated or joined by an unplanned one, or "
                     "when a run's namespace, run id, method or configuration differs from this plan",
        "episodes_per_condition": episodes,
        "episodes_basis": f"per condition, the smallest n whose t interval half-width is at most delta_J/2 at the "
                          f"pilot's largest standard deviation among V_exclusive, V_progressive and the "
                          f"interaction; at least {args.minimum}, at most {args.cap} by the local budget",
        "heldout": {"namespace": "heldout", "first_episode": 0, "fidelity": "replay"},
        "namespaces": {"tuning": "calibration episodes 0-7", "pilot": "calibration episodes 1000+",
                       "heldout": "heldout episodes 0..n-1"},
        "seed_derivation": "SHA-256 of 'namespace/condition/episode/stream/...'; first 8 bytes as the seed",
        "interval": "two-sided 95% Student t interval of episode-level paired differences",
        "resources": {"workers": args.workers, "memory_limit_mb": args.memory_limit_mb,
                      "pilot_per_episode_arm_wall_s": pilot["per_episode_arm_wall_s"],
                      "pilot_peak_worker_memory_mb": pilot["peak_worker_memory_mb"],
                      "heldout_runs": runs,
                      "heldout_wall_estimate_s": runs * pilot["per_episode_arm_wall_s"] / args.workers},
        "inputs": {"profile_version": profile["version"], "profile_sha256": sha256_file(profile_path),
                   "tuning_sha256": sha256_file(tuning_path), "pilot_sha256": sha256_file(pilot_path),
                   "source_sha256": source_digest(), "source_commit": source_commit},
        "fidelity": {"batch": "replay", "validation": "image fidelity on the first episodes of each condition"},
    }
    write_json(Path(args.out), protocol)
    document = Path(args.document)
    document.parent.mkdir(parents=True, exist_ok=True)
    document.write_text(protocol_markdown(protocol, Path(args.out).as_posix()), encoding="utf-8", newline="\n")
    print(f"protocol with episodes per condition {episodes}, {runs} runs -> {args.out}, {document}")
    return 0


def planned_episodes(protocol: dict, condition: str) -> list[int]:
    first = protocol["heldout"]["first_episode"]
    return list(range(first, first + protocol["episodes_per_condition"][condition]))


def command_heldout(args: argparse.Namespace) -> int:
    protocol_path, profile_path = Path(args.protocol), Path(args.profile)
    protocol = read_json(protocol_path)
    protocol_sha256 = sha256_file(protocol_path)
    if args.allow_uncommitted:
        freeze_commit = head_commit = None
    else:
        if git("status", "--porcelain", "--", str(protocol_path), str(profile_path), "src", "tools"):
            raise ValueError("commit the frozen protocol, the profile and the code before running held-out episodes")
        freeze_commit = git("log", "-n", "1", "--format=%H", "--", str(protocol_path))
        if not freeze_commit:
            raise ValueError("the protocol has never been committed")
        head_commit = git("rev-parse", "HEAD")
    source = source_digest()
    if source != protocol["inputs"]["source_sha256"]:
        raise ValueError("the code differs from the code the protocol froze; freeze again before held-out runs")
    if sha256_file(profile_path) != protocol["inputs"]["profile_sha256"]:
        raise ValueError("the profile differs from the one the protocol froze")
    held = protocol["heldout"]
    episodes = {condition: planned_episodes(protocol, condition) for condition in protocol["conditions"]}
    run_id = uuid.uuid4().hex
    tasks = [task(config_from(protocol, condition), condition, held["namespace"], episode, method, held["fidelity"],
                  {"run_id": run_id})
             for condition in protocol["conditions"] for method in protocol["arms"][condition].values()
             for episode in episodes[condition]]
    started = time.perf_counter()
    records = run_tasks(tasks, args.workers, profile_path)
    wall = time.perf_counter() - started
    unchanged(source)
    out = Path(args.out)
    write_json(out / "episodes.json", {"protocol_sha256": protocol_sha256, "source_sha256": source, "run_id": run_id,
                                       "namespace": held["namespace"], "episodes": episodes, "records": records},
               records_key="records")
    failed = [r for r in records if r["status"] != "ok"]
    manifest = {"freeze_commit": freeze_commit, "head_commit": head_commit, "run_id": run_id,
                "protocol_sha256": protocol_sha256, "source_sha256": source,
                "profile_version": protocol["inputs"]["profile_version"],
                "episodes_per_condition": {c: len(e) for c, e in episodes.items()}, "runs": len(records),
                "failed_runs": len(failed),
                "outcomes_sha256": outcomes_digest(records),
                "workers": args.workers, "wall_s": wall,
                "peak_worker_memory_mb": max((r["peak_memory_mb"] or 0) for r in records),
                "python": platform.python_version(), "platform": platform.platform(),
                "episodes_sha256": sha256_file(out / "episodes.json")}
    write_json(out / "manifest.json", manifest)
    if args.record:
        write_json(Path(args.record), manifest)
    print(f"{len(records)} held-out runs, {len(failed)} failed, in {wall:.0f} s -> {out}")
    return 0


class IntegrityError(ValueError):
    """Stored episodes are not exactly the runs the frozen protocol planned; nothing is published from them."""


def planned_runs(protocol: dict) -> dict:
    """(condition, arm, episode) -> (method digest, configuration digest) for every run the protocol plans."""
    try:
        plan = {}
        for condition in protocol["conditions"]:
            episodes = planned_episodes(protocol, condition)
            config = digest(config_to_dict(config_from(protocol, condition)))
            arms = protocol["arms"][condition]
            if set(arms) != set(ARMS):
                raise IntegrityError(f"the protocol's arms for {condition} are not the study's")
            for arm, method in arms.items():
                for episode in episodes:
                    plan[(condition, arm, episode)] = (digest(method), config)
        return plan
    except (KeyError, TypeError) as error:
        raise IntegrityError(f"the protocol lacks a field the plan needs: {error!r}") from error


def check_episodes(protocol: dict, protocol_sha256: str, document: dict) -> list[dict]:
    """Check stored episodes against the frozen plan; return the failed runs, which the protocol allows.

    Raises IntegrityError, listing the first problems, when the episodes name another protocol or code
    digest, or when any planned run is missing, repeated, joined by an unplanned run, or carries another
    namespace, run id, method or configuration than planned, or a successful run has no finite J.
    """
    if not isinstance(document, dict):
        raise IntegrityError("the episodes file is not a JSON object")
    if document.get("protocol_sha256") != protocol_sha256:
        raise IntegrityError(f"the episodes name protocol {document.get('protocol_sha256')}, not {protocol_sha256}")
    expected_source = protocol.get("inputs", {}).get("source_sha256")
    if document.get("source_sha256") != expected_source:
        raise IntegrityError(f"the episodes ran code {document.get('source_sha256')}, not the frozen {expected_source}")
    plan = planned_runs(protocol)
    namespace = protocol["heldout"]["namespace"]
    problems, seen = [], {}
    records = document.get("records")
    if not isinstance(records, list):
        raise IntegrityError("the episodes file has no record list")
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            problems.append(f"record {index} is not a JSON object")
            continue
        key = (record.get("condition"), record.get("arm"), record.get("episode"))
        if key not in plan:
            problems.append(f"record {index} {key} is not a planned run")
            continue
        if key in seen:
            problems.append(f"run {key} appears twice (records {seen[key]} and {index})")
            continue
        seen[key] = index
        method, config = plan[key]
        for field, wanted in (("namespace", namespace), ("run_id", document.get("run_id")),
                              ("method_sha256", method), ("config_sha256", config)):
            if record.get(field) != wanted:
                problems.append(f"run {key} has {field} {record.get(field)!r}, planned {wanted!r}")
        if record.get("status") == "ok":
            cost = record.get("cost")
            if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost):
                problems.append(f"run {key} succeeded without a finite J ({cost!r})")
        elif record.get("status") != "failed":
            problems.append(f"run {key} has status {record.get('status')!r}")
    missing = sorted(set(plan) - set(seen))
    if missing:
        problems.append(f"{len(missing)} planned runs are missing, first {missing[:3]}")
    if problems:
        more = f"; and {len(problems) - 8} more problems" if len(problems) > 8 else ""
        raise IntegrityError("; ".join(problems[:8]) + more)
    return [r for r in records if r["status"] == "failed"]


def verdict(interval: dict, delta: float) -> str:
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


def analyze(records: list[dict], protocol: dict) -> dict:
    """Intervals, contrasts and verdicts per condition, with explicit denominators.

    The records must be the protocol's planned runs (see check_episodes). A failed run removes its
    episode from every arm of that condition, so the pairing never changes silently; the condition
    then reports how many planned episodes were complete and every verdict reads ``incomplete``.
    """
    delta = protocol["metric"]["delta_J"]
    by_condition = {}
    for condition in protocol["conditions"]:
        planned = planned_episodes(protocol, condition)
        rows = [r for r in records if r["condition"] == condition]
        failed = sorted((r for r in rows if r["status"] != "ok"), key=lambda r: (r["episode"], r["arm"]))
        excluded = sorted({r["episode"] for r in failed})
        complete = [e for e in planned if e not in excluded]
        kept = [r for r in rows if r["episode"] in complete]
        denominators = {"planned_episodes": len(planned), "complete_episodes": len(complete),
                        "excluded_episodes": excluded,
                        "failed_runs": [{"arm": r["arm"], "episode": r["episode"], "error": r.get("error")}
                                        for r in failed]}
        if len(complete) < 2:
            by_condition[condition] = {**denominators, "episodes": len(complete), "arms": None, "contrasts": None,
                                       "allowed_off": None, "verdicts": None, "secondary_means": None,
                                       "status": "incomplete"}
            continue
        table = costs_by(kept)[condition]
        entry = differences({condition: table}, complete)[condition]
        arms = {arm: stats.mean_interval([table[arm][e] for e in complete]).as_dict() for arm in ARMS}
        intervals = {name: stats.mean_interval(values).as_dict() for name, values in entry["contrasts"].items()}
        allowed = protocol["primary"]["allowed_off"][condition]
        off = {}
        for mode, (silent, _) in PRIMARY.items():
            chosen = allowed[mode]
            off[mode] = stats.paired([table[silent][e] for e in complete],
                                     [table[chosen][e] for e in complete]).as_dict()
            off[mode]["chosen"] = chosen
        verdicts = {name: ("incomplete" if excluded else verdict(intervals[name], delta)) for name in intervals}

        metrics = {}
        for record in kept:
            bucket = metrics.setdefault(record["arm"], {})
            for key in ("rms_position_mm", "rms_speed_mm_s", "rms_control_mm_s2", "mean_age_us", "worst_group_cost"):
                bucket.setdefault(key, []).append(record["metrics"][key])
            for key in ("missed_ticks", "refine_dropped", "superseded", "skipped_cpu", "precise", "progressive",
                        "fast"):
                bucket.setdefault(key, []).append(record["counts"][key])
            bucket.setdefault("group_failures", []).append(record["metrics"]["group_failures"])
            bucket.setdefault("feedback_share", []).append(
                record["ledger"]["feedback"] / (record["ledger"]["window_us"][1] - record["ledger"]["window_us"][0]))
        means = {arm: {k: sum(v) / len(v) for k, v in values.items()} for arm, values in metrics.items()}
        by_condition[condition] = {**denominators, "episodes": len(complete), "arms": arms, "contrasts": intervals,
                                   "allowed_off": off, "verdicts": verdicts, "secondary_means": means,
                                   "status": "incomplete" if excluded else "complete"}
    return {"protocol_sha256": None, "delta_J": delta, "conditions": by_condition}


def command_analyze(args: argparse.Namespace) -> int:
    """Check the stored episodes against the frozen protocol, then recompute every table from them.

    Any integrity problem raises before anything is written, so no result file can come from them.
    """
    protocol_path, episodes_path = Path(args.protocol), Path(args.episodes)
    protocol, document = read_json(protocol_path), read_json(episodes_path)
    protocol_sha256, episodes_sha256 = sha256_file(protocol_path), sha256_file(episodes_path)
    if not isinstance(document, dict) or not isinstance(protocol, dict):
        raise IntegrityError("the protocol and the episodes must be JSON objects")
    manifest_path = None if args.no_manifest else Path(args.manifest or episodes_path.with_name("manifest.json"))
    if manifest_path is not None:
        if not manifest_path.exists():
            raise IntegrityError(f"no manifest at {manifest_path}; pass --no-manifest to analyse without one")
        manifest = read_json(manifest_path)
        if manifest.get("episodes_sha256") != episodes_sha256:
            raise IntegrityError("the episodes file is not the one its manifest records")
        if manifest.get("protocol_sha256") != protocol_sha256 or manifest.get("run_id") != document.get("run_id"):
            raise IntegrityError("the manifest names another protocol or run")
    failed = check_episodes(protocol, protocol_sha256, document)
    results = analyze(document["records"], protocol)
    results.update(protocol_sha256=protocol_sha256, episodes_sha256=episodes_sha256,
                   source_sha256=document["source_sha256"], run_id=document["run_id"],
                   outcomes_sha256=outcomes_digest(document["records"]),
                   manifest_checked=manifest_path is not None, failed_runs=len(failed))
    write_json(Path(args.out), results)
    for condition, entry in results["conditions"].items():
        c = entry["contrasts"]
        counts = f"{entry['complete_episodes']}/{entry['planned_episodes']}"
        if c is None:
            print(f"{condition:10s} {counts} INCOMPLETE: too few complete episodes for an interval")
            continue
        print(f"{condition:10s} {counts}", " ".join(
            f"{name}={c[name]['mean']:+.4f}[{c[name]['low']:+.4f},{c[name]['high']:+.4f}]"
            for name in ("V_exclusive", "V_progressive", "interaction")),
            "INCOMPLETE" if entry["status"] == "incomplete" else "")
    return 0


# --- corrections: what a corrected implementation changes, without replacing the frozen record ------


def compare_records(old: list[dict], new: list[dict]) -> dict:
    """Run by run, how a rerun of the same plan differs from stored records, per condition and arm."""
    key = lambda r: (r["condition"], r["arm"], r["episode"])
    before, after = {key(r): r for r in old}, {key(r): r for r in new}
    if set(before) != set(after) or len(before) != len(old) or len(after) != len(new):
        raise IntegrityError("the rerun does not cover exactly the stored runs")
    arms: dict = {}
    for k in sorted(before):
        a, b = before[k], after[k]
        entry = arms.setdefault(f"{k[0]}/{k[1]}", {"runs": 0, "changed_runs": 0, "failed_runs": 0,
                                                    "mean_delta_J": 0.0, "max_abs_delta_J": 0.0, "count_changes": {}})
        entry["runs"] += 1
        if a["status"] != "ok" or b["status"] != "ok":
            entry["failed_runs"] += 1
            continue
        delta = b["cost"] - a["cost"]
        changed = {name: b["counts"].get(name, 0) - a["counts"].get(name, 0)
                   for name in set(a["counts"]) | set(b["counts"]) if b["counts"].get(name, 0) != a["counts"].get(name, 0)}
        if delta or changed or a["metrics"] != b["metrics"] or a["ledger"] != b["ledger"]:
            entry["changed_runs"] += 1
        entry["mean_delta_J"] += delta
        entry["max_abs_delta_J"] = max(entry["max_abs_delta_J"], abs(delta))
        for name, value in changed.items():
            entry["count_changes"][name] = entry["count_changes"].get(name, 0) + value
    for entry in arms.values():
        entry["mean_delta_J"] /= entry["runs"]
    return arms


def _summary(interval: dict | None, delta: float | None = None) -> dict | None:
    """An interval's mean and bounds, with the frozen verdict when it is a contrast."""
    if interval is None:
        return None
    kept = {k: interval[k] for k in ("n", "mean", "low", "high")}
    return kept if delta is None else kept | {"verdict": verdict(interval, delta)}


def command_recheck(args: argparse.Namespace) -> int:
    """Run the frozen held-out plan with this code and compare every run with the stored episodes.

    The stored episodes stay the study's held-out record and are first checked against the frozen
    protocol; the rerun only shows which results a corrected implementation changes. Its episodes go to
    runs/ and analysis still refuses them, because their code is not the frozen code.
    """
    protocol_path, profile_path = Path(args.protocol), Path(args.profile)
    protocol, original = read_json(protocol_path), read_json(Path(args.episodes))
    protocol_sha256 = sha256_file(protocol_path)
    check_episodes(protocol, protocol_sha256, original)
    if sha256_file(profile_path) != protocol["inputs"]["profile_sha256"]:
        raise ValueError("the profile differs from the one the protocol froze")
    source, held, run_id = source_digest(), protocol["heldout"], uuid.uuid4().hex
    tasks = [task(config_from(protocol, condition), condition, held["namespace"], episode, method, held["fidelity"],
                  {"run_id": run_id})
             for condition in protocol["conditions"] for method in protocol["arms"][condition].values()
             for episode in planned_episodes(protocol, condition)]
    started = time.perf_counter()
    records = run_tasks(tasks, args.workers, profile_path)
    wall = time.perf_counter() - started
    unchanged(source)
    out = Path(args.out)
    write_json(out / "episodes.json", {"purpose": "the frozen plan rerun with corrected code", "run_id": run_id,
                                       "protocol_sha256": protocol_sha256, "source_sha256": source,
                                       "frozen_source_sha256": protocol["inputs"]["source_sha256"],
                                       "records": records}, records_key="records")
    delta = protocol["metric"]["delta_J"]
    before, after = analyze(original["records"], protocol), analyze(records, protocol)
    conditions = {}
    for condition in protocol["conditions"]:
        old, new = before["conditions"][condition], after["conditions"][condition]
        conditions[condition] = {
            "arms": {arm: {"old": _summary((old["arms"] or {}).get(arm)), "new": _summary((new["arms"] or {}).get(arm))}
                     for arm in ARMS},
            "contrasts": {name: {"old": _summary((old["contrasts"] or {}).get(name), delta),
                                 "new": _summary((new["contrasts"] or {}).get(name), delta)}
                          for name in sorted(set(old["contrasts"] or {}) | set(new["contrasts"] or {}))},
            "status": {"old": old["status"], "new": new["status"]}}
    summary = {"protocol_sha256": protocol_sha256, "frozen_source_sha256": protocol["inputs"]["source_sha256"],
               "source_sha256": source, "original_episodes_sha256": sha256_file(Path(args.episodes)),
               "original_outcomes_sha256": outcomes_digest(original["records"]),
               "rerun_outcomes_sha256": outcomes_digest(records), "rerun_episodes_sha256": sha256_file(out / "episodes.json"),
               "runs": len(records), "failed_runs": sum(r["status"] != "ok" for r in records), "wall_s": wall,
               "workers": args.workers, "peak_worker_memory_mb": max((r["peak_memory_mb"] or 0) for r in records),
               "runs_by_arm": compare_records(original["records"], records), "conditions": conditions}
    write_json(Path(args.summary), summary)
    for name, entry in summary["runs_by_arm"].items():
        if entry["changed_runs"]:
            print(f"{name:24s} {entry['changed_runs']:3d}/{entry['runs']} runs changed, mean dJ {entry['mean_delta_J']:+.5f}")
    print(f"{len(records)} runs in {wall:.0f} s; unchanged arms omitted -> {args.summary}")
    return 0


def always_precise(method: dict) -> bool:
    """Whether a candidate's rule sends every non-dark frame down the precise path."""
    policy = method["policy"]
    if policy["kind"] == "coder":
        return method["margin_us"] <= -NEVER
    return policy["kind"] in ("history", "quantized", "oracle") and policy["threshold"] <= 0


def compare_tuning(old: dict, new: dict) -> dict:
    """Per condition and arm: the chosen candidate, its cost and the full ranking before and after."""
    rows = {}
    for condition, arms in old["conditions"].items():
        for arm, entry in arms.items():
            redone = new["conditions"][condition][arm]
            costs = {"old": [c["mean_cost"] for c in entry["candidates"]],
                     "new": [c["mean_cost"] for c in redone["candidates"]]}
            if [c["method"] for c in entry["candidates"]] != [c["method"] for c in redone["candidates"]]:
                raise IntegrityError(f"{condition}/{arm}: the two tunings tried different candidates")
            ranking = {side: sorted(range(len(c)), key=lambda i, c=c: (c[i], i)) for side, c in costs.items()}
            precise = [i for i, c in enumerate(entry["candidates"]) if always_precise(c["method"])]
            other = [i for i, c in enumerate(entry["candidates"]) if not always_precise(c["method"])]
            best = lambda indices, c: min(indices, key=lambda i: (c[i], i)) if indices else None
            runner_up = {side: best(other, c) for side, c in costs.items()}
            baseline = {side: best(precise, c) for side, c in costs.items()}
            rows[f"{condition}/{arm}"] = {
                "chosen": {"old": entry["chosen"], "new": redone["chosen"]},
                "chosen_always_precise": {"old": always_precise(entry["method"]), "new": always_precise(redone["method"])},
                "chosen_cost": {side: costs[side][(entry if side == "old" else redone)["chosen"]] for side in costs},
                # The best rule that sometimes leaves the precise path, against the best always-precise one:
                # a negative gap means some other rule beat always-precise on these episodes.
                "best_other": {side: None if runner_up[side] is None else
                               {"candidate": runner_up[side], "cost": costs[side][runner_up[side]],
                                "gap": None if baseline[side] is None else
                                costs[side][runner_up[side]] - costs[side][baseline[side]]} for side in costs},
                "candidates_changed": sum(a != b for a, b in zip(costs["old"], costs["new"])),
                "max_abs_delta": max(abs(a - b) for a, b in zip(costs["old"], costs["new"])),
                "ranking_changed": ranking["old"] != ranking["new"], "ranking": ranking}
    return rows


def command_compare_tuning(args: argparse.Namespace) -> int:
    rows = compare_tuning(read_json(Path(args.old)), read_json(Path(args.new)))
    write_json(Path(args.out), {"old_sha256": sha256_file(Path(args.old)), "new_sha256": sha256_file(Path(args.new)),
                                "arms": rows})
    for name, row in rows.items():
        if row["candidates_changed"]:
            other = row["best_other"]["new"]
            print(f"{name:24s} chosen {row['chosen']['old']}->{row['chosen']['new']}, {row['candidates_changed']:2d} "
                  f"candidates changed (max {row['max_abs_delta']:.4f}), best other gap "
                  f"{other['gap'] if other and other['gap'] is not None else float('nan'):+.4f}{' RANKING CHANGED' if row['ranking_changed'] else ''}")
    print(f"-> {args.out}")
    return 0


def command_offline(args: argparse.Namespace) -> int:
    protocol = read_json(Path(args.protocol))
    arms = {c: {arm: m for arm, m in protocol["arms"][c].items() if arm in args.arms} for c in args.conditions}
    configs = {c: config_from(protocol, c) for c in args.conditions}
    records = evaluate(arms, args.namespace, list(range(args.episodes)), args.workers, configs=configs)
    for record in sorted(records, key=lambda r: (r["condition"], r["episode"], r["arm"])):
        outcome = f"J={record['cost']:.4f}" if record["status"] == "ok" else f"failed: {record['error']}"
        print(f"{record['condition']:10s} {record['episode']:3d} {record['arm']:14s} {outcome}")
    return 0


def command_validate_image(args: argparse.Namespace) -> int:
    protocol = read_json(Path(args.protocol))
    arms = {c: {arm: protocol["arms"][c][arm] for arm in args.arms} for c in args.conditions}
    configs = {c: config_from(protocol, c) for c in args.conditions}
    episodes = list(range(args.episodes))
    source = source_digest()
    started = time.perf_counter()
    image = require_ok(evaluate(arms, args.namespace, episodes, args.workers, "image", configs), "image")
    replay = require_ok(evaluate(arms, args.namespace, episodes, args.workers, "replay", configs), "replay")
    unchanged(source)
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
                                "protocol_sha256": sha256_file(Path(args.protocol)), "source_sha256": source,
                                "image_minus_replay": summary, "rows": rows})
    print(json.dumps(summary, indent=1)[:2000])
    return 0


def trace_window(traces: dict, group: int = 0, period_us: int = BASE.period_us,
                 tolerances: dict | None = None) -> dict:
    """Pick the window where the two arms' deliveries for one group differ most, and extract it.

    The first arm is the reference. The chosen frame is the one whose delivery the second arm makes
    latest relative to the first; the window runs from its sample to two control ticks after both
    deliveries, so the extract follows that frame from the image to the control that used it.
    """
    (first, a), (second, b) = list(traces.items())[:2]
    frames_a = {r["frame"]: r for r in a["trace"]["rows"] if "frame" in r and r["group"] == group}
    frames_b = {r["frame"]: r for r in b["trace"]["rows"] if "frame" in r and r["group"] == group}
    best, gap = None, None
    for frame, row in frames_a.items():
        other = frames_b.get(frame)
        if row["delivered"] and other and other["delivered"]:
            difference = other["delivered"][0] - row["delivered"][0]
            if gap is None or difference > gap:
                best, gap = frame, difference
    row_a, row_b = frames_a[best], frames_b[best]
    period = period_us
    start = row_a["sample_us"] - period // 2
    end = max(row_a["delivered"][0], row_b["delivered"][0]) + 2 * period
    # JSON files sort their keys, so the reference arm and the compared arm are named explicitly.
    extract = {"group": group, "frame": best, "delivery_gap_us": gap, "window_us": [start, end],
               "order": [first, second], "tolerances": tolerances or _tolerances(BASE), "arms": {}}
    for arm, data in ((first, a), (second, b)):
        trace = data["trace"]
        extract["arms"][arm] = {
            "cost": data["cost"],
            "frames": [f for f in trace["frames"] if f["start_us"] is not None and f["start_us"] < end
                       and (f["end_us"] or end) > start],
            "sensing_frames": [r for r in trace["rows"] if "frame" in r and r["group"] == group
                               and start <= r["sample_us"] <= end],
            "control": [r for r in trace["rows"] if "tick" in r and r["group"] == group
                        and start - period <= r["t_us"] <= end + period],
            "transactions": [t for t in trace["transactions"] if t["station"] == f"leader{group}"
                             and t["request_ready_us"] is not None and start - period <= t["request_ready_us"] <= end],
        }
    return extract


def command_trace(args: argparse.Namespace) -> int:
    protocol = read_json(Path(args.protocol))
    profile = calibration.ServiceProfile(read_json(PROFILE_PATH))
    config = config_from(protocol, args.condition)
    scenario = make_scenario(config, args.namespace, args.condition, args.episode)
    source = source_digest()
    traces = {}
    for arm in args.arms:
        result = run_episode(config, scenario, method_from_dict(protocol["arms"][args.condition][arm]), profile,
                             trace=True)
        traces[arm] = {"cost": result.cost, "group_costs": list(result.group_costs), "counts": result.counts,
                       "trace": result.trace}
    header = {"condition": args.condition, "namespace": args.namespace, "episode": args.episode,
              "protocol_sha256": sha256_file(Path(args.protocol)), "source_sha256": source}
    write_json(Path(args.full_out), {**header, "arms": traces})
    write_json(Path(args.out), {**header, **trace_window(traces, args.group, config.period_us, _tolerances(config))})
    print({arm: round(t["cost"], 4) for arm, t in traces.items()}, "->", args.out)
    return 0


CATEGORY = {"sensing data": 0, "background data": 1, "feedback": 2, "request, grant, ack": 3}


def _category(frame: dict) -> int:
    if frame["kind"] == "data":
        return CATEGORY["sensing data" if frame["source"].startswith("leader") else "background data"]
    return CATEGORY["feedback" if frame["kind"] == "feedback" else "request, grant, ack"]


def _tolerances(config: FleetConfig) -> dict:
    return {"position_mm": config.tol_position_mm, "speed_mm_s": config.tol_speed_mm_s,
            "control_mm_s2": config.control_ref_mm_s2}


def stage_cost(row: dict, tolerances: dict) -> float:
    """One control tick's term of J for one group."""
    return ((row["e_p"] / tolerances["position_mm"]) ** 2 + (row["e_v"] / tolerances["speed_mm_s"]) ** 2
            + (row["u"] / tolerances["control_mm_s2"]) ** 2)


def trace_figure(extract: dict, title: str) -> str:
    start, end = extract["window_us"]
    lanes, markers, line_series = [], [], []
    arms = extract.get("order") or list(extract["arms"])
    tolerances = extract.get("tolerances") or _tolerances(BASE)
    inks = ({"stroke": "var(--ink2)"}, {"stroke": "var(--ink)", "dash": "5 3"})
    for series, arm in enumerate(arms):
        data = extract["arms"][arm]
        spans = []
        for frame in data["frames"]:
            tip = (f"{arm}: {frame['id']} ({frame['kind']} from {frame['source']}) "
                   f"{frame['start_us']}-{frame['end_us']} us"
                   + (f", symbol {frame['wire_symbol']}" if frame["wire_symbol"] is not None else "")
                   + (f", {frame['path']} estimate" if frame["path"] else ""))
            spans.append({"start": frame["start_us"], "end": frame["end_us"] or end, "series": _category(frame),
                          "tip": tip})
        lanes.append({"label": f"channel, {arm}", "spans": spans})
        lane = len(lanes) - 1
        for row in data["sensing_frames"]:
            if row["frame"] != extract["frame"]:
                continue
            markers.append({"t": row["sample_us"], "lane": lane, "shape": "tick",
                            "tip": f"{arm}: leader {extract['group']} samples frame {row['frame']} at "
                                   f"{row['sample_us']} us ({row['action']})"})
            for at, path in row["published"]:
                markers.append({"t": at, "lane": lane, "shape": "triangle",
                                "tip": f"{arm}: {path} result of frame {row['frame']} ready at {at} us"})
            if row["delivered"]:
                markers.append({"t": row["delivered"][0], "lane": lane, "shape": "dot",
                                "tip": f"{arm}: follower receives frame {row['frame']} at {row['delivered'][0]} us"})

        def tip(r, arm=arm):
            newest = r.get("latest_sample_us")
            return (f"{arm}, tick at {r['t_us'] / 1000:g} ms: newest sample used "
                    + (f"{newest / 1000:g} ms, {(r['t_us'] - newest) / 1000:g} ms old" if newest is not None else "none")
                    + f"; stage cost {stage_cost(r, tolerances):.2f} (e_p {r['e_p']:.2f} mm, e_v {r['e_v']:.1f} mm/s, "
                      f"u {r['u']:.0f} mm/s2)")

        aged = [r for r in data["control"] if r.get("latest_sample_us") is not None]
        line_series.append({"name": f"sample age, {arm}", **inks[series % 2],
                            "points": [(r["t_us"], (r["t_us"] - r["latest_sample_us"]) / 1000) for r in aged],
                            "tips": [tip(r) for r in aged]})
    ticks = sorted({r["t_us"] for data in extract["arms"].values() for r in data["control"]})
    gap = extract["delivery_gap_us"]
    subtitle = (f"Group {extract['group']}, frame {extract['frame']}: delivered {abs(gap)} us "
                f"{'later' if gap >= 0 else 'earlier'} with {arms[1]} than with {arms[0]}; vertical hairlines are "
                f"control ticks")
    return svgplot.timeline(lanes, title=title, subtitle=subtitle, start_us=start, end_us=end, ticks_us=ticks,
                            categories=[(v, k) for k, v in CATEGORY.items()], markers=markers,
                            marker_legend=[("tick", "sample"), ("triangle", "result ready"),
                                           ("dot", "delivered to follower")],
                            line_panel={"y_label": f"Age (ms) of the newest sample the follower of group "
                                                   f"{extract['group']} uses at each control tick; hover a point "
                                                   f"for its stage cost",
                                        "series": line_series})


CONTRAST_ROWS = (
    ("V_exclusive", "V, exclusive: silent - quantized", 0),
    ("V_progressive", "V, progressive: silent - quantized", 0),
    ("interaction", "I = V exclusive - V progressive", 0),
    ("broadcast_cost_exclusive", "filler cost: filler - silent", 1),
    ("content_gain_exclusive", "content: filler - quantized", 1),
    ("free_queue_value_exclusive", "free queue: silent - oracle", 1),
    ("refinement_effect_silent", "refinement: r0 - r1 silent", 1),
)


def contrast_figure(results: dict) -> str:
    panels = []
    for condition, entry in results["conditions"].items():
        if entry["contrasts"] is None:
            continue
        rows = []
        for key, label, series in CONTRAST_ROWS:
            c = entry["contrasts"][key]
            rows.append({"label": label, "mean": c["mean"], "low": c["low"], "high": c["high"], "series": series,
                         "tip": f"{condition}, {label}: {c['mean']:+.4f} [{c['low']:+.4f}, {c['high']:+.4f}], "
                                f"n = {c['n']}"})
        state = ", incomplete" if entry.get("status") == "incomplete" else ""
        panels.append({"title": f"{condition} ({entry['episodes']} episodes{state})", "rows": rows})
    return svgplot.interval_panels(
        panels, title="Paired differences in closed-loop cost J on held-out episodes",
        subtitle=f"Mean and 95% t interval per condition; positive favours the second arm; band: within "
                 f"\u00b1delta_J = {results['delta_J']}",
        x_label="difference in J", band=results["delta_J"],
        legend=[(0, "primary contrasts"), (1, "controls and references")])


def cost_figure(results: dict) -> str:
    panels = []
    labels = {"r0_silent": "exclusive, silent", "r0_quantized": "exclusive, quantized feedback",
              "r1_silent": "progressive, silent", "r1_quantized": "progressive, quantized feedback"}
    for condition, entry in results["conditions"].items():
        if entry["arms"] is None:
            continue
        rows = []
        for arm, label in labels.items():
            a = entry["arms"][arm]
            rows.append({"label": label, "mean": a["mean"], "low": a["low"], "high": a["high"],
                         "series": 0 if arm.startswith("r0") else 1,
                         "tip": f"{condition}, {label}: J = {a['mean']:.4f} [{a['low']:.4f}, {a['high']:.4f}]"})
        panels.append({"title": condition, "rows": rows})
    return svgplot.interval_panels(
        panels, title="Closed-loop cost J of the four primary cells",
        subtitle="Mean and 95% t interval over held-out episodes; lower is better",
        x_label="J (tolerance-normalised)", legend=[(0, "exclusive paths"), (1, "progressive refinement allowed")])


def command_figures(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = read_json(Path(args.results))
    (out / "contrasts.svg").write_text(contrast_figure(results), encoding="utf-8", newline="\n")
    (out / "costs.svg").write_text(cost_figure(results), encoding="utf-8", newline="\n")
    if args.trace and Path(args.trace).exists():
        extract = read_json(Path(args.trace))
        title = f"Event trace: {extract['condition']} episode {extract['episode']}"
        (out / "trace.svg").write_text(trace_figure(extract, title), encoding="utf-8", newline="\n")
    print(f"figures -> {out}")
    return 0


VERDICTS_ZH = {"meaningful gain": "有意义收益", "meaningful loss": "有意义损失",
               "equivalent within delta_J": "±δ_J 内等效", "gain below or near delta_J": "收益不足 δ_J",
               "loss below or near delta_J": "损失不足 δ_J", "undetermined": "未定", "incomplete": "不完整"}
CONTRASTS_ZH = (
    ("V_exclusive", "V（互斥）：静默 − 量化"), ("V_progressive", "V（渐进）：静默 − 量化"),
    ("interaction", "交互差 I"),
    ("broadcast_cost_exclusive", "广播代价（互斥）：无信息帧 − 静默"),
    ("broadcast_cost_progressive", "广播代价（渐进）"),
    ("content_gain_exclusive", "内容收益（互斥）：无信息帧 − 量化"),
    ("content_gain_progressive", "内容收益（渐进）"),
    ("task_minus_quantized_exclusive", "任务编码 − 量化（互斥）"),
    ("task_minus_quantized_progressive", "任务编码 − 量化（渐进）"),
    ("free_queue_value_exclusive", "免费队列价值（互斥）：静默 − 全队列"),
    ("free_queue_value_progressive", "免费队列价值（渐进）"),
    ("refinement_effect_silent", "精化效应（静默）：r0 − r1"),
)


def _half(interval: dict) -> float:
    return (interval["high"] - interval["low"]) / 2


def results_tables(results: dict) -> str:
    """The report's tables as Markdown, rendered from results.json alone."""
    conditions = [c for c, entry in results["conditions"].items()]
    lines = ["**四格闭环代价 J**（均值 ± 95% t 区间半宽，越低越好）", "",
             "| 工况 | 完整/计划回合 | 互斥·静默 | 互斥·量化 | 渐进·静默 | 渐进·量化 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for condition in conditions:
        entry = results["conditions"][condition]
        counts = f"{entry['complete_episodes']}/{entry['planned_episodes']}"
        if entry["arms"] is None:
            lines.append(f"| {condition} | {counts} | 不完整 | 不完整 | 不完整 | 不完整 |")
            continue
        cells = [f"{entry['arms'][arm]['mean']:.4f} ± {_half(entry['arms'][arm]):.4f}"
                 for arm in ("r0_silent", "r0_quantized", "r1_silent", "r1_quantized")]
        lines.append(f"| {condition} | {counts} | " + " | ".join(cells) + " |")
    lines += ["", "**主比较**（回合级配对差的均值与 95% t 区间；正值有利于量化反馈；δ_J = "
              f"{results['delta_J']}）", "",
              "| 工况 | V（互斥） | V（渐进） | 交互差 I |", "| --- | --- | --- | --- |"]
    for condition in conditions:
        entry = results["conditions"][condition]
        if entry["contrasts"] is None:
            lines.append(f"| {condition} | 不完整 | 不完整 | 不完整 |")
            continue
        cells = []
        for name in ("V_exclusive", "V_progressive", "interaction"):
            c = entry["contrasts"][name]
            cells.append(f"{c['mean']:+.4f} [{c['low']:+.4f}, {c['high']:+.4f}] {VERDICTS_ZH[entry['verdicts'][name]]}")
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    lines += ["", "**对照与参考**（配对差均值 ± 95% t 区间半宽；正值有利于减号后的臂）", "",
              "| 对照 | " + " | ".join(conditions) + " |", "| --- |" + " ---: |" * len(conditions)]
    for name, label in CONTRASTS_ZH[3:]:
        cells = []
        for condition in conditions:
            c = (results["conditions"][condition]["contrasts"] or {}).get(name)
            cells.append("不完整" if c is None else f"{c['mean']:+.4f} ± {_half(c):.4f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "**可关闭反馈时的设计期选择**（静默 − 所选臂；所选臂即静默时差值恒为 0）", "",
              "| 工况 | 互斥：所选臂 | 互斥：差值 | 渐进：所选臂 | 渐进：差值 |", "| --- | --- | ---: | --- | ---: |"]
    for condition in conditions:
        off = results["conditions"][condition]["allowed_off"]
        if off is None:
            lines.append(f"| {condition} | 不完整 | | 不完整 | |")
            continue
        cells = []
        for mode in ("exclusive", "progressive"):
            cells += [off[mode]["chosen"], f"{off[mode]['mean']:+.4f} ± {_half(off[mode]):.4f}"]
        lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    lines += ["", "**次要指标**（各回合均值；互斥格）", "",
              "| 工况 | 臂 | 间距 RMS mm | 速度 RMS mm/s | 控制 RMS mm/s² | 平均测量龄 µs | 反馈占空 | 组失败 | CPU 跳帧 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for condition in conditions:
        means = results["conditions"][condition]["secondary_means"]
        if means is None:
            continue
        for arm in ("r0_silent", "r0_filler", "r0_quantized", "r0_oracle"):
            m = means[arm]
            lines.append(f"| {condition} | {arm} | {m['rms_position_mm']:.3f} | {m['rms_speed_mm_s']:.2f} | "
                         f"{m['rms_control_mm_s2']:.1f} | {m['mean_age_us']:.0f} | {m['feedback_share']:.4f} | "
                         f"{m['group_failures']:.2f} | {m['skipped_cpu']:.2f} |")
    return "\n".join(lines) + "\n"


def command_tables(args: argparse.Namespace) -> int:
    """Write the tables to a file and name it, or with ``--out -`` send their UTF-8 bytes to standard
    output; either way a console that cannot print the text cannot make the command fail."""
    text = results_tables(read_json(Path(args.results)))
    if args.out == "-":
        sys.stdout.flush()
        sys.stdout.buffer.write(text.encode("utf-8"))
        sys.stdout.buffer.flush()
        return 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    print(f"tables -> {args.out}")
    return 0


def _run_scaled(task: tuple) -> dict:
    condition, scale, episode, method = task
    config = replace(config_for(condition), cpu_scale=scale)
    scenario = make_scenario(config, "calibration", f"sweep-{condition}", episode)
    result = run_episode(config, scenario, method_from_dict(method), _PROFILE)
    return {"scale": scale, "episode": episode, "arm": method["name"], "policy": method["policy"],
            "cost": result.cost, "counts": result.counts}


def command_sweep(args: argparse.Namespace) -> int:
    """Exploratory, outside the frozen protocol: how much would free, perfect queue knowledge be worth
    if every sensing path were slower by a factor? Calibration namespace only."""
    fixed = {action: Method(f"always_{action.value}", True, "silent", Policy("fixed", low=action))
             for action in (Action.FAST, Action.PRECISE, Action.PROGRESSIVE)}
    families = {"exclusive": "r0_oracle", "progressive": "r1_oracle"}
    tasks = []
    for scale in args.scales:
        for episode in range(args.episodes):
            methods = list(fixed.values()) + candidates("r0_oracle") + candidates("r1_oracle")
            tasks.extend((args.condition, scale, episode, method.describe()) for method in methods)
    context = multiprocessing.get_context("spawn")
    with context.Pool(args.workers, initializer=_init, initargs=(str(PROFILE_PATH),)) as pool:
        records = pool.map(_run_scaled, tasks, chunksize=4)
    summary = {}
    for scale in args.scales:
        rows = sorted((r for r in records if r["scale"] == scale), key=lambda r: r["episode"])
        costs = lambda arm, threshold=None: [r["cost"] for r in rows if r["arm"] == arm and (
            threshold is None or r["policy"]["threshold"] == threshold)]
        always = {f"always_{a.value}": costs(f"always_{a.value}") for a in fixed}
        entry = {"always": {name: sum(c) / len(c) for name, c in always.items()}}
        for mode, family in families.items():
            allowed = ["always_fast", "always_precise"] + (["always_progressive"] if mode == "progressive" else [])
            best_fixed = min(allowed, key=lambda name: sum(always[name]))
            oracle = {t: costs(family, t) for t in HISTORY_THRESHOLDS}
            best = min(oracle, key=lambda t: (sum(oracle[t]), t))
            entry[mode] = {"best_fixed": best_fixed, "best_oracle_threshold_us": best,
                           "free_queue_value": stats.paired(always[best_fixed], oracle[best]).as_dict()}
        summary[str(scale)] = entry
    write_json(Path(args.out), {"exploratory": True, "condition": args.condition, "episodes": args.episodes,
                                "namespace": "calibration", "summary": summary})
    for scale, entry in summary.items():
        print(scale, {k: round(v, 4) for k, v in entry["always"].items()},
              {mode: (entry[mode]["best_fixed"], entry[mode]["best_oracle_threshold_us"],
                      round(entry[mode]["free_queue_value"]["mean"], 4)) for mode in families})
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
    pilot.add_argument("--episodes", type=int, default=32)
    pilot.add_argument("--cap", type=int, default=1000)
    pilot.add_argument("--out", default=str(STUDY_DIR / "pilot.json"))
    add_workers(pilot)
    pilot.set_defaults(run=command_pilot)
    freeze = commands.add_parser("freeze", help="write the protocol to commit before held-out runs")
    freeze.add_argument("--tuning", default=str(STUDY_DIR / "tuning.json"))
    freeze.add_argument("--pilot", default=str(STUDY_DIR / "pilot.json"))
    freeze.add_argument("--minimum", type=int, default=30)
    freeze.add_argument("--cap", type=int, default=1000)
    freeze.add_argument("--memory-limit-mb", type=int, default=4096)
    freeze.add_argument("--out", default=str(STUDY_DIR / "protocol.json"))
    freeze.add_argument("--document", default=str(Path("docs") / "protocols" / "STUDY-001.md"))
    freeze.add_argument("--profile", default=str(PROFILE_PATH))
    freeze.add_argument("--allow-uncommitted", action="store_true", help="for tests only")
    add_workers(freeze)
    freeze.set_defaults(run=command_freeze)
    heldout = commands.add_parser("heldout", help="run the frozen protocol on held-out episodes")
    heldout.add_argument("--protocol", default=str(STUDY_DIR / "protocol.json"))
    heldout.add_argument("--out", default=str(Path("runs") / "study_001" / "heldout"))
    heldout.add_argument("--record", default=str(STUDY_DIR / "heldout" / "manifest.json"),
                         help="a copy of the manifest to keep under version control; empty to skip")
    heldout.add_argument("--profile", default=str(PROFILE_PATH))
    heldout.add_argument("--allow-uncommitted", action="store_true", help="for tests only")
    add_workers(heldout)
    heldout.set_defaults(run=command_heldout)
    analyze_parser = commands.add_parser("analyze", help="recompute the result tables from stored episodes")
    analyze_parser.add_argument("--protocol", default=str(STUDY_DIR / "protocol.json"))
    analyze_parser.add_argument("--episodes", default=str(Path("runs") / "study_001" / "heldout" / "episodes.json"))
    analyze_parser.add_argument("--out", default=str(STUDY_DIR / "results.json"))
    analyze_parser.add_argument("--manifest", help="default: manifest.json beside the episodes")
    analyze_parser.add_argument("--no-manifest", action="store_true", help="analyse episodes that have no manifest")
    analyze_parser.set_defaults(run=command_analyze)
    corrected = STUDY_DIR / "corrected"
    recheck = commands.add_parser("recheck", help="rerun the frozen held-out plan with this code and compare")
    recheck.add_argument("--protocol", default=str(STUDY_DIR / "protocol.json"))
    recheck.add_argument("--episodes", default=str(Path("runs") / "study_001" / "heldout" / "episodes.json"))
    recheck.add_argument("--profile", default=str(PROFILE_PATH))
    recheck.add_argument("--out", default=str(Path("runs") / "study_001" / "heldout_corrected"))
    recheck.add_argument("--summary", default=str(corrected / "heldout_comparison.json"))
    add_workers(recheck)
    recheck.set_defaults(run=command_recheck)
    compare = commands.add_parser("compare-tuning", help="compare two tuning files candidate by candidate")
    compare.add_argument("--old", default=str(STUDY_DIR / "tuning.json"))
    compare.add_argument("--new", default=str(corrected / "tuning.json"))
    compare.add_argument("--out", default=str(corrected / "tuning_comparison.json"))
    compare.set_defaults(run=command_compare_tuning)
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
    trace.add_argument("--arms", nargs="+", default=["r0_silent", "r0_quantized"])
    trace.add_argument("--group", type=int, default=0)
    trace.add_argument("--out", default=str(STUDY_DIR / "trace" / "trace.json"))
    trace.add_argument("--full-out", default=str(Path("runs") / "study_001" / "trace_full.json"))
    trace.set_defaults(run=command_trace)
    sweep = commands.add_parser("sweep", help="exploratory: value of free queue knowledge under slower paths")
    sweep.add_argument("--condition", default="poisson")
    sweep.add_argument("--scales", nargs="+", type=float, default=[1.0, 4.0, 8.0, 16.0, 32.0])
    sweep.add_argument("--episodes", type=int, default=4)
    sweep.add_argument("--out", default=str(STUDY_DIR / "exploration" / "cpu_scale_sweep.json"))
    add_workers(sweep)
    sweep.set_defaults(run=command_sweep)
    figures = commands.add_parser("figures", help="draw the report figures from results and the trace extract")
    figures.add_argument("--results", default=str(STUDY_DIR / "results.json"))
    figures.add_argument("--trace", default=str(STUDY_DIR / "trace" / "trace.json"))
    figures.add_argument("--out", default=str(Path("docs") / "reports" / "figures"))
    figures.set_defaults(run=command_figures)
    tables = commands.add_parser("tables", help="render the report's tables as Markdown from results.json")
    tables.add_argument("--results", default=str(STUDY_DIR / "results.json"))
    tables.add_argument("--out", default=str(STUDY_DIR / "tables.md"), help="a file, or - for standard output")
    tables.set_defaults(run=command_tables)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
