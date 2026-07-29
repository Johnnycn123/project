"""STUDY-005 pilot, frozen protocol, held-out runs and the mechanism runs of decision 0007.

* ``pilot`` runs the held-out plan and a set of single-opportunity samples on fresh episodes to size the held-out
  sample and the mechanism sample (``calibration/pilot.json.gz``).
* ``freeze`` writes ``protocol.json`` from the committed calibration; ``heldout`` runs every frozen arm on the held-out
  episodes in chunks saved as they finish, and ``mechanism`` runs the fixed rule R*'s budget curves and the four worlds
  of the sampled opportunities (``heldout/``, ``mechanism/``). A saved chunk is reused only when its whole task list,
  the run code and the protocol all match.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

from . import ladder_profile as lp
from . import stats
from . import study3 as s3
from . import study5 as s5
from .calibration import derive_seed
from .study import config_to_dict, digest, read_json, sha256_file, source_digest, write_json

PILOT_PATH = s5.CALIBRATION_DIR / "pilot.json.gz"
PROTOCOL_PATH = s5.STUDY_DIR / "protocol.json"
HELDOUT_DIR = s5.STUDY_DIR / "heldout"
MECHANISM_DIR = s5.STUDY_DIR / "mechanism"
CHUNK_EPISODES = 20
PILOT = {"episodes": 40, "mechanism_samples": 240}
SAMPLE_SIZE = {"half_width": 0.002, "alpha": 0.05, "min": 200, "max": 800}
MECHANISM = {"curve_episodes": 200, "min_samples": 1000, "max_samples": 4000, "target_hours": 1.0,
             "x8_curve_episodes": 100, "x8_samples": 500}
RECORD_KEYS = ("cost", "group_costs", "metrics", "counts", "ledger", "diagnostics", "feedback_log")


# --- the held-out plan --------------------------------------------------------------------------------------------


def reads_symbol(method: dict) -> bool:
    policy = method["policy"]
    return policy.get("split") == "symbol" or policy["kind"] in ("quantized", "coder")


def mechanism_rule(select: dict) -> dict:
    """R*: Q_1's winner if it reads the symbol, else the best symbol-reading candidate of Q_1 by selection cost."""
    entry = select["cells"]["Q1"]
    chosen = entry["candidates"][entry["selected"]]
    if reads_symbol(chosen["method"]):
        return {"source": "Q1 winner", "candidate": chosen["index"], "method": chosen["method"]}
    readers = [c for c in entry["candidates"] if reads_symbol(c["method"])]
    if not readers:
        return {"source": "none", "candidate": None, "method": None}
    best = min(readers, key=lambda c: (c["mean_J"], c["index"]))
    return {"source": "best symbol-reading candidate of Q1", "candidate": best["index"], "method": best["method"]}


def _arm(role, kind, budget, method, *, cell=None, candidate=None, winner=False, detailed=False, note="") -> dict:
    return {"role": role, "kind": kind, "budget": budget, "cell": cell, "candidate": candidate, "winner": winner,
            "detailed": detailed, "method": method, "note": note}


def arm_plan(selects: dict, frequency: dict) -> dict:
    """Every held-out arm, per condition. x4: S; per budget Q, N, M (Q's rule given 0), R (S's rule, paid broadcast,
    deliveries masked) and the identity arms IQ, IN (S's rule on the quantized and null broadcasts); periodic Q and R
    at the intermediate budgets; the ablation's best new and best old rules of every broadcast cell. x8 (descriptive):
    S and, at p† and 1, Q, N, M, R and the ablation."""
    arms = {}
    for role, select in selects.items():
        thresholds = select["thresholds_us"]
        s_rule = s5.winner(select, "S")
        arms[f"{role}/S"] = _arm(role, "S", "0", {**s_rule["method"], "name": f"{role}/S"}, cell="S",
                                 candidate=select["cells"]["S"]["selected"], winner=True, detailed=True)
        budgets = [b for b in select["budgets"] if b != "0"]
        for b in budgets:
            for kind in ("Q", "N"):
                cell = f"{kind}{b}"
                chosen = s5.winner(select, cell)
                arms[f"{role}/{cell}"] = _arm(role, kind, b, {**chosen["method"], "name": f"{role}/{cell}"}, cell=cell,
                                              candidate=select["cells"][cell]["selected"], winner=True, detailed=True)
                for side in ("new", "old"):
                    index = select["cells"][cell][f"best_{side}"]
                    if index != select["cells"][cell]["selected"]:
                        method = select["cells"][cell]["candidates"][index]["method"]
                        arms[f"{role}/{cell}/{side}"] = _arm(role, f"{kind}-{side}", b, {**method, "name": f"{role}/{cell}/{side}"},
                                                             cell=cell, candidate=index)
            q = s5.winner(select, f"Q{b}")["method"]
            arms[f"{role}/M{b}"] = _arm(role, "M", b, {**q, "name": f"{role}/M{b}", "feedback": "constant"},
                                        cell=f"Q{b}", detailed=True)
            arms[f"{role}/R{b}"] = _arm(role, "R", b, s5.cell_method(f"Q{b}", _policy(s_rule), thresholds,
                                                                     feedback="masked", name=f"{role}/R{b}"),
                                        cell="S", detailed=True)
            if role == "x4":
                for kind, feedback in (("IQ", "quantized"), ("IN", "uninformative")):
                    arms[f"{role}/{kind}{b}"] = _arm(role, kind, b, s5.cell_method(f"Q{b}", _policy(s_rule), thresholds,
                                                                                   feedback=feedback,
                                                                                   name=f"{role}/{kind}{b}"), cell="S")
                if b in s5.INTERMEDIATE:
                    periodic_q = {**q, "name": f"{role}/PQ{b}", "calendar": ["periodic", s5.p_value(b)]}
                    arms[f"{role}/PQ{b}"] = _arm(role, "PQ", b, periodic_q, cell=f"Q{b}")
                    arms[f"{role}/PR{b}"] = _arm(role, "PR", b, s5.cell_method(f"Q{b}", _policy(s_rule), thresholds,
                                                                               feedback="masked", calendar="periodic",
                                                                               name=f"{role}/PR{b}"), cell="S")
    return arms


def _policy(candidate: dict):
    from .study import method_from_dict
    return method_from_dict(candidate["method"]).policy


def arm_tasks(arms: dict, conditions: dict, namespace: str, episodes: list) -> list[dict]:
    tasks = []
    for arm in sorted(arms):
        spec = arms[arm]
        c = conditions[spec["role"]]
        keep = ["cost", "group_costs", "metrics", "counts", "ledger", "feedback_log"] + (
            ["diagnostics"] if spec["detailed"] else [])
        tasks += [s5.task([arm, e], c["config"], namespace, c["name"], e, spec["method"], keep=keep,
                          diagnose=spec["detailed"], feedback_log=spec["method"]["feedback"] != "silent")
                  for e in episodes]
    return tasks


# --- the mechanism plan -----------------------------------------------------------------------------------------------

CURVE_MODES = {"normal": "quantized", "mask": "masked", "constant": "constant"}


def curve_tasks(rule: dict, condition: dict, namespace: str, episodes: list, role: str) -> list[dict]:
    tasks = []
    for budget in s5.BUDGETS:
        for mode, feedback in CURVE_MODES.items():
            method = {**rule, "name": f"{role}/curve/{mode}/{budget}", "feedback": feedback,
                      "calendar": ["bernoulli", s5.p_value(budget)]}
            tasks += [s5.task([f"curve/{mode}/{budget}", e], condition["config"], namespace, condition["name"], e,
                              method, keep=["cost", "ledger", "feedback_log"], feedback_log=True) for e in episodes]
    return tasks


def opportunities(config: dict) -> list[tuple[int, int]]:
    """Every opportunity of an episode: (group, tick) whose broadcast time is not before zero."""
    groups, ticks, period, lead = config["groups"], config["ticks"], config["period_us"], config["feedback_lead_us"]
    out = []
    for g in range(groups):
        for k in range(ticks):
            if k * period + (2 * g + 1) * period // (2 * groups) - lead >= 0:
                out.append((g, k))
    return out


def sample_plan(condition: dict, namespace: str, count: int, first_episode: int = 0) -> list[dict]:
    """One sample per episode: p uniform on (0, 1) and one opportunity uniform over the episode's, both from SHA-256
    seeds of the sample's own key, apart from the scenario and the calendar."""
    frame = opportunities(condition["config"])
    plan = []
    for s in range(first_episode, first_episode + count):
        draw = random.Random(derive_seed(namespace, condition["name"], s, "mechanism-sample"))
        p = draw.random()
        group, tick = frame[draw.randrange(len(frame))]
        plan.append({"episode": s, "p": p, "group": group, "tick": tick, "n": len(frame)})
    return plan


def world_tasks(rule: dict, condition: dict, namespace: str, plan: list[dict], role: str) -> list[dict]:
    tasks = []
    for sample in plan:
        method = {**rule, "name": f"{role}/worlds", "feedback": "quantized", "calendar": ["bernoulli", sample["p"]]}
        for world in ("off", "on", "mask", "constant"):
            tasks.append(s5.task([f"world/{world}", sample["episode"]], condition["config"], namespace,
                                 condition["name"], sample["episode"], method, keep=["cost", "ledger"],
                                 opportunity={"group": sample["group"], "tick": sample["tick"], "world": world}))
    return tasks


# --- pilot ------------------------------------------------------------------------------------------------------------


def conditions_of(selects: dict) -> dict:
    out = {}
    for role in selects:
        c = s5.condition(role)
        out[role] = {"name": c["name"], "config": config_to_dict(c["config"]), "thresholds_us": c["thresholds_us"]}
    return out


def load_selects() -> dict:
    return {role: lp.read_gz(s5.select_path(role)) for role in s5.CONDITIONS if s5.select_path(role).exists()}


def needed(sd: float, statements: int) -> int:
    return stats.episodes_for_half_width(max(sd, 1e-9), SAMPLE_SIZE["half_width"], 1 - SAMPLE_SIZE["alpha"] / statements,
                                         cap=SAMPLE_SIZE["max"])


def command_pilot(args: argparse.Namespace) -> int:
    source, started = s5.run_digest(), time.perf_counter()
    selects = load_selects()
    frequency = read_json(s5.FREQUENCY_PATH)
    for select in selects.values():
        if select["run_sha256"] != source:
            raise SystemExit("the code changed since selection")
    arms = arm_plan(selects, frequency)
    conditions = conditions_of(selects)
    episodes = list(range(PILOT["episodes"]))
    tasks = arm_tasks(arms, conditions, s5.NAMESPACES["pilot"], episodes)
    rule = mechanism_rule(selects["x4"])
    plan = sample_plan(conditions["x4"], s5.NAMESPACES["pilot"], PILOT["mechanism_samples"], first_episode=10_000)
    if rule["method"] is not None:
        tasks += world_tasks(rule["method"], conditions["x4"], s5.NAMESPACES["pilot"], plan, "x4")
    runs = s5.run_pool(tasks, args.workers)
    s5.run_unchanged(source)
    costs: dict = {}
    for r in runs:
        costs.setdefault(r["key"][0], {})[r["key"][1]] = r["cost"]
    p_dagger = frequency["p_dagger"]
    diff = lambda a, b: [costs[a][e] - costs[b][e] for e in episodes]
    components = {"S - Qdagger": diff("x4/S", f"x4/Q{p_dagger}"), "Q1 - Qdagger": diff("x4/Q1", f"x4/Q{p_dagger}")}
    sds = {k: stats.mean_interval(v).sd for k, v in components.items()}
    secondary = {}
    for b in s5.INTERMEDIATE:
        for name, other in (("S", "x4/S"), ("Q1", "x4/Q1")):
            values = diff(other, f"x4/Q{b}")
            secondary[f"{name} - Q{b}"] = stats.mean_interval(values).sd
    n = max([SAMPLE_SIZE["min"]] + [needed(sd, 2) for sd in sds.values()])
    worlds = {}
    for r in runs:
        if str(r["key"][0]).startswith("world/"):
            worlds.setdefault(r["key"][1], {})[r["key"][0].split("/")[1]] = r["cost"]
    estimates = [sample["n"] * (worlds[sample["episode"]]["off"] - worlds[sample["episode"]]["on"]) for sample in plan
                 if sample["episode"] in worlds]
    world_wall = s3._mean(r["wall_s"] for r in runs if str(r["key"][0]).startswith("world/")) if worlds else None
    run_wall = s3._mean(r["wall_s"] for r in runs)
    throughput = len(runs) / (time.perf_counter() - started)
    samples = MECHANISM["min_samples"]
    if world_wall:
        affordable = int(MECHANISM["target_hours"] * 3600 * throughput / 4)
        samples = max(MECHANISM["min_samples"], min(MECHANISM["max_samples"], affordable))
    document = {"namespace": s5.NAMESPACES["pilot"], "episodes": episodes, "run_sha256": source, "arms": len(arms),
                "runs": len(runs), "sd": sds, "secondary_sd": secondary, "sample_size_rule": SAMPLE_SIZE,
                "episodes_needed": min(n, SAMPLE_SIZE["max"]), "p_dagger": p_dagger, "mechanism_rule": rule["source"],
                "mechanism": {"samples_run": len(estimates), "estimate_mean": s3._mean(estimates) if estimates else None,
                              "estimate_sd": stats.mean_interval(estimates).sd if len(estimates) > 1 else None,
                              "nonzero": sum(1 for x in estimates if x != 0), "samples_chosen": samples,
                              "rule": MECHANISM},
                "per_run_wall_s": run_wall, "throughput_runs_per_s": throughput,
                "wall_s": time.perf_counter() - started, "workers": args.workers,
                "peak_worker_memory_mb": max((r["peak_memory_mb"] or 0) for r in runs), **s5.environment(),
                "costs": costs, "world_costs": worlds}
    content = lp.write_gz(PILOT_PATH, document)
    print(f"G components sd {({k: round(v, 5) for k, v in sds.items()})}; held-out episodes {document['episodes_needed']}")
    print(f"mechanism: {len(estimates)} samples, n(J0 - J1) mean {document['mechanism']['estimate_mean']}, sd "
          f"{document['mechanism']['estimate_sd']}, nonzero {document['mechanism']['nonzero']}; chosen {samples}")
    print(f"pilot {len(runs)} runs in {document['wall_s']:.0f} s -> {PILOT_PATH} (content sha256 {content[:16]})")
    return 0


# --- protocol ---------------------------------------------------------------------------------------------------------


def input_files(roles) -> dict:
    paths = {"opportunity": s5.OPPORTUNITY_PATH, "profile": s5.PROFILE_PATH, "frequency": s5.FREQUENCY_PATH,
             "pilot": PILOT_PATH}
    for role in roles:
        paths[f"train_{role}"] = s5.train_path(role)
        paths[f"select_{role}"] = s5.select_path(role)
    return {name: {"path": str(path).replace("\\", "/"), "sha256": sha256_file(path)} for name, path in paths.items()}


def build_protocol(selects: dict, frequency: dict, pilot: dict, *, commit: str) -> dict:
    arms = arm_plan(selects, frequency)
    conditions = conditions_of(selects)
    p_dagger = frequency["p_dagger"]
    n = pilot["episodes_needed"]
    rule = mechanism_rule(selects["x4"])
    samples = pilot["mechanism"]["samples_chosen"]
    return {
        "study": "STUDY-005", "kind": "frozen protocol", "design": "docs/protocols/STUDY-005-design.md",
        "conditions": conditions, "budgets": list(s5.BUDGETS), "p_dagger": p_dagger,
        "arms": arms, "arm_order": sorted(arms),
        "heldout": {"namespace": s5.NAMESPACES["heldout"], "episodes": [0, n], "chunk_episodes": CHUNK_EPISODES,
                    "unit": "whole episode", "stopping": "fixed sample size, no interim look"},
        "mechanism": {"rule": rule, "namespace": s5.NAMESPACES["mechanism"],
                      "curve": {"x4": [0, MECHANISM["curve_episodes"]], "x8": [0, MECHANISM["x8_curve_episodes"]],
                                "modes": CURVE_MODES, "budgets": list(s5.BUDGETS)},
                      "samples": {"x4": samples, "x8": MECHANISM["x8_samples"], "first_episode": 0,
                                  "frame": "every opportunity (group, tick) with a broadcast time not before zero, "
                                           "equal inclusion probability 1/n per sample; p uniform on (0, 1); one "
                                           "sample per episode"},
                      "estimators": "n (J0 - J1) unbiased for -F'(p); its mean over samples unbiased for F(0) - F(1); "
                                    "the three terms likewise; whole-episode curves give F(0) - F(1) directly"},
        "inference": {
            "primary": {"G": "min{E[J(S) - J(Q†)], E[J(Q1) - J(Q†)]}",
                        "intervals": "two-sided t at 1 - 0.05/2 for each paired difference, joint 95%; G lies in "
                                     "[min of lows, min of highs]",
                        "reading": "lower > 0 supports a simultaneous improvement, upper <= 0 excludes a strict one, "
                                   "otherwise undecided",
                        "tails": {"bootstrap_resamples": 10000, "seed": ["study005", "G"],
                                  "rule": "the episode bootstrap at the same levels must give the same reading, "
                                          "otherwise undecided (tails)"}},
            "engineering": "E[J(S) - J(Q†)] against delta_J = 0.05 with the same interval",
            "secondary": "for each intermediate budget, both paired differences against S and Q1, Bonferroni over the 8 "
                         "two-sided intervals; 'at least one improves' needs one G_p lower bound above 0, 'all "
                         "excluded' needs every G_p upper bound at or below 0",
            "descriptive": "decomposition S - N_p, N_p - M_p, M_p - Q_p, resource S - R_p; identities R_p = IQ_p = IN_p; "
                           "registered broadcasts, airtime, delivery and delay; periodic calendars; ablation of the new "
                           "method; x8",
            "failures": "a missing, duplicate, misfiled or failed run, or a non-finite cost, stops the analysis it "
                        "belongs to"},
        "sample_size": {"rule": SAMPLE_SIZE, "pilot_sd": pilot["sd"], "episodes": n},
        "budget": s5.BUDGET, "namespaces": s5.NAMESPACES, "new_grid": s5.NEW_GRID, "old_grid": s5.OLD_GRID,
        "inputs": {"run_sha256": s5.run_digest(), "source_sha256": source_digest(), "source_commit": commit,
                   "files": input_files(sorted(selects))},
    }


def command_freeze(args: argparse.Namespace) -> int:
    selects = load_selects()
    frequency, pilot = read_json(s5.FREQUENCY_PATH), lp.read_gz(PILOT_PATH)
    if pilot["run_sha256"] != s5.run_digest():
        raise SystemExit("the code changed since the pilot")
    paths = [s5.FREQUENCY_PATH, PILOT_PATH] + [s5.select_path(r) for r in selects] + [s5.train_path(r) for r in selects]
    if not s3.committed(*paths):
        raise SystemExit("commit the calibration before freezing")
    protocol = build_protocol(selects, frequency, pilot, commit=s3.git("rev-parse", "HEAD"))
    write_json(PROTOCOL_PATH, protocol)
    print(f"protocol -> {PROTOCOL_PATH}: {len(protocol['arms'])} arms x {protocol['heldout']['episodes'][1]} episodes; "
          f"p† = {protocol['p_dagger']}; mechanism samples {protocol['mechanism']['samples']}")
    return 0


def load_protocol(require_commit: bool, path: Path = PROTOCOL_PATH) -> tuple[dict, str]:
    protocol = read_json(path)
    if require_commit and not s3.committed(path):
        raise SystemExit("commit the protocol before the held-out runs")
    if s5.run_digest() != protocol["inputs"]["run_sha256"]:
        raise SystemExit("the code that runs episodes is not the frozen code")
    for name, entry in protocol["inputs"]["files"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise SystemExit(f"input {name} is not the frozen one")
    return protocol, sha256_file(path)


# --- chunked runs -----------------------------------------------------------------------------------------------------


def run_chunked(tasks_of_chunk, chunks: list, label: str, protocol_sha: str, workers: int, chunk_dir: Path) -> list:
    """Run each chunk's tasks once; a saved chunk is reused only under the same full task list, code and protocol."""
    source = s5.run_digest()
    results, started = [], time.perf_counter()
    for index, chunk in enumerate(chunks):
        tasks = tasks_of_chunk(chunk)
        path = chunk_dir / f"{label}-{index:04d}.json.gz"
        chunk_results = s5.cached_pool(path, tasks, workers, source, extra=protocol_sha, allow_failures=True)
        for r, t in zip(chunk_results, tasks):
            if r["key"] != t["key"]:
                raise RuntimeError(f"{label}: a saved chunk is out of order at {t['key']}")
            r["method_sha256"] = digest(t["method"])
            r["opportunity"] = t.get("opportunity")
        results += chunk_results
        print(f"{label}: chunk {index + 1}/{len(chunks)} done, {time.perf_counter() - started:.0f} s", flush=True)
    return results


def write_records(results: list, protocol: dict, protocol_sha: str, label: str, out: Path, scope: dict) -> dict:
    """Group the runs by arm and role, and write one file per role and a manifest of what they hold."""
    by_role: dict = {}
    failed, memory, wall = 0, 0.0, 0.0
    for r in results:
        arm, e = r["key"][0], r["key"][1]
        role = protocol["arms"][arm]["role"] if arm in protocol["arms"] else scope["role"]
        record = {"episode": e, "status": r["status"], "method_sha256": r["method_sha256"],
                  "opportunity": r.get("opportunity"), "wall_s": r["wall_s"], "peak_memory_mb": r["peak_memory_mb"]}
        if r["status"] == "ok":
            record.update({k: r[k] for k in RECORD_KEYS if k in r})
        else:
            record["error"] = r["error"]
            failed += 1
        by_role.setdefault(role, {}).setdefault(arm, []).append(record)
        memory = max(memory, r["peak_memory_mb"] or 0)
        wall += r["wall_s"]
    manifest = {"protocol_sha256": protocol_sha, "run_sha256": s5.run_digest(), "source_sha256": source_digest(),
                "head_commit": s3.git("rev-parse", "HEAD"), "label": label, **scope, "runs": len(results),
                "failed_runs": failed, "run_wall_s_total": wall, "peak_worker_memory_mb": memory,
                **s5.environment(), "files": {}}
    for role, arms in by_role.items():
        arms = {arm: sorted(records, key=lambda r: r["episode"]) for arm, records in sorted(arms.items())}
        document = {"protocol_sha256": protocol_sha, "run_sha256": manifest["run_sha256"], "label": label, "role": role,
                    **scope, "arms": arms}
        path = out / f"{label}-{role}.json.gz"
        content = lp.write_gz(path, document)
        manifest["files"][role] = {"path": path.name, "file_sha256": sha256_file(path), "content_sha256": content,
                                   "outcomes_sha256": {arm: digest([{k: r.get(k) for k in ("episode", "status", "cost",
                                                                                         "ledger", "counts")}
                                                                    for r in records]) for arm, records in arms.items()}}
    write_json(out / f"{label}-manifest.json", manifest)
    return manifest


def command_heldout(args: argparse.Namespace) -> int:
    protocol, protocol_sha = load_protocol(require_commit=not args.allow_uncommitted)
    first, last = protocol["heldout"]["episodes"]
    size = protocol["heldout"]["chunk_episodes"]
    chunks = [list(range(e, min(e + size, last))) for e in range(first, last, size)]
    started = time.perf_counter()
    results = run_chunked(lambda part: arm_tasks(protocol["arms"], protocol["conditions"], protocol["heldout"]["namespace"],
                                                 part), chunks, "heldout", protocol_sha, args.workers,
                          s5.RUNS_DIR / "heldout_chunks")
    manifest = write_records(results, protocol, protocol_sha, "heldout", HELDOUT_DIR,
                             {"namespace": protocol["heldout"]["namespace"], "episodes": [first, last]})
    print(f"{manifest['runs']} held-out runs, {manifest['failed_runs']} failed, {time.perf_counter() - started:.0f} s")
    return 0


def command_mechanism(args: argparse.Namespace) -> int:
    protocol, protocol_sha = load_protocol(require_commit=not args.allow_uncommitted)
    mech = protocol["mechanism"]
    rule = mech["rule"]["method"]
    if rule is None:
        print("no symbol-reading rule: the mechanism has no support and is not run")
        return 0
    started = time.perf_counter()
    for role in sorted(protocol["conditions"]):
        c = protocol["conditions"][role]
        first, last = mech["curve"][role]
        curve_chunks = [list(range(e, min(e + CHUNK_EPISODES, last))) for e in range(first, last, CHUNK_EPISODES)]
        curve = run_chunked(lambda part: curve_tasks(rule, c, mech["namespace"], part, role), curve_chunks,
                            f"curve-{role}", protocol_sha, args.workers, s5.RUNS_DIR / "mechanism_chunks")
        plan = sample_plan(c, mech["namespace"], mech["samples"][role], mech["samples"]["first_episode"])
        sample_chunks = [plan[i:i + 100] for i in range(0, len(plan), 100)]
        worlds = run_chunked(lambda part: world_tasks(rule, c, mech["namespace"], part, role), sample_chunks,
                             f"worlds-{role}", protocol_sha, args.workers, s5.RUNS_DIR / "mechanism_chunks")
        scope = {"namespace": mech["namespace"], "role": role}
        write_records(curve, protocol, protocol_sha, f"curve-{role}", MECHANISM_DIR, scope)
        write_records(worlds, protocol, protocol_sha, f"worlds-{role}", MECHANISM_DIR, scope)
        write_json(MECHANISM_DIR / f"plan-{role}.json", {"protocol_sha256": protocol_sha, "samples": plan})
    print(f"mechanism runs done in {time.perf_counter() - started:.0f} s -> {MECHANISM_DIR}")
    return 0


def register(commands) -> None:
    parser = commands.add_parser("pilot", help="size the held-out and mechanism samples")
    parser.add_argument("--workers", type=int, default=8)
    parser.set_defaults(run=command_pilot)
    parser = commands.add_parser("freeze", help="write the protocol from the committed calibration")
    parser.set_defaults(run=command_freeze)
    for name, handler in (("heldout", command_heldout), ("mechanism", command_mechanism)):
        parser = commands.add_parser(name, help=f"run the frozen {name} plan in resumable chunks")
        parser.add_argument("--workers", type=int, default=12)
        parser.add_argument("--allow-uncommitted", action="store_true")
        parser.set_defaults(run=handler)
