"""STUDY-006 pilot, frozen protocol and held-out runs.

* ``pilot`` runs every held-out arm on fresh episodes to size the held-out sample by the design's rule
  (``calibration/pilot.json.gz``).
* ``freeze`` writes ``protocol.json`` from the committed calibration; ``heldout`` runs every frozen arm on the held-out
  episodes in chunks saved as they finish (``heldout/``). A saved chunk is reused only when its whole task list, the run
  code and the protocol all match.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from . import ladder_profile as lp
from . import stats
from . import study3 as s3
from . import study6 as s6
from .study import config_to_dict, digest, method_from_dict, read_json, sha256_file, source_digest, write_json

PILOT_PATH = s6.CALIBRATION_DIR / "pilot.json.gz"
PROTOCOL_PATH = s6.STUDY_DIR / "protocol.json"
HELDOUT_DIR = s6.STUDY_DIR / "heldout"
CHUNK_EPISODES = 20
PILOT = {"episodes": 40}
SAMPLE_SIZE = {"half_width": 0.003, "level": 0.95, "pilot_df": PILOT["episodes"] - 1, "min": 200, "max": 800}
RECORD_KEYS = ("cost", "group_costs", "metrics", "counts", "ledger", "diagnostics", "feedback_log")
PRIMARY = ("S", "Q")
SECONDARY = (("S", "F"), ("N", "Q"), ("S", "N"))


# --- the held-out plan ------------------------------------------------------------------------------------------------


def _arm(kind: str, method: dict, *, cell=None, candidate=None, detailed=False, note="") -> dict:
    return {"kind": kind, "cell": cell, "candidate": candidate, "detailed": detailed, "method": method, "note": note}


def chosen_entry(select: dict, finalists: dict, letter: str) -> dict:
    chosen = finalists["chosen"][letter]
    entry = select["cells"][chosen["cell"]]["candidates"][chosen["index"]]
    if entry["method"]["name"] != chosen["name"] or entry["index"] != chosen["index"]:
        raise ValueError(f"the finalist {letter} does not match its selection record")
    return entry


def arm_plan(select_main: dict, select_null: dict, finalists_main: dict, finalists_null: dict) -> dict:
    """Every held-out arm: S*, Q†, F*, N*, the resource arm R† (S*'s rule paying p†'s quantized broadcast with every
    delivery masked); descriptive: the other budget winners and the three silent anchors."""
    thresholds = select_main["thresholds_us"]
    p_dagger = finalists_main["p_dagger"]
    arms = {}
    for letter, select, finalists in (("S", select_main, finalists_main), ("Q", select_main, finalists_main),
                                      ("F", select_main, finalists_main), ("N", select_null, finalists_null)):
        entry = chosen_entry(select, finalists, letter)
        cell = finalists["chosen"][letter]["cell"]
        arms[letter] = _arm(letter, {**entry["method"], "name": letter}, cell=cell, candidate=entry["index"],
                            detailed=True)
    s_policy = method_from_dict(arms["S"]["method"]).policy
    arms["R"] = _arm("R", s6.cell_method(f"Q{p_dagger}", s_policy, thresholds, feedback="masked", name="R"),
                     cell="S", candidate=arms["S"]["candidate"], detailed=True,
                     note="S*'s rule; p†'s quantized broadcast charged and every delivery masked")
    for b in s6.BUDGETS:
        if b != p_dagger:
            entry = s6.winner(select_main, f"Q{b}")
            arms[f"Q{b}"] = _arm("Qp", {**entry["method"], "name": f"Q{b}"}, cell=f"Q{b}", candidate=entry["index"])
    for action in s6.ACTIONS:
        arms[f"A/{action}"] = _arm("anchor", s6.cell_method("S", s6.anchor(action), thresholds, name=f"A/{action}"),
                                   cell="S")
    return arms


def arm_tasks(arms: dict, condition: dict, namespace: str, episodes: list) -> list[dict]:
    tasks = []
    for arm in sorted(arms):
        spec = arms[arm]
        keep = ["cost", "group_costs", "metrics", "counts", "ledger", "feedback_log"] + (
            ["diagnostics"] if spec["detailed"] else [])
        tasks += [s6.task([arm, e], condition["config"], namespace, condition["name"], e, spec["method"], keep=keep,
                          diagnose=spec["detailed"], feedback_log=spec["method"]["feedback"] != "silent")
                  for e in episodes]
    return tasks


def main_condition() -> dict:
    c = s6.condition(s6.MAIN)
    return {"name": c["name"], "config": config_to_dict(c["config"]), "thresholds_us": c["thresholds_us"]}


def load_calibration(source: str) -> tuple:
    selects = {side: lp.read_gz(s6.select_path(side)) for side in ("main", "null")}
    finalists = {side: read_json(s6.finalists_path(side)) for side in ("main", "null")}
    for side in ("main", "null"):
        if selects[side]["run_sha256"] != source or finalists[side]["run_sha256"] != source:
            raise SystemExit(f"the code changed since the {side} side was calibrated")
    if finalists["null"]["select_sha256"] != sha256_file(s6.select_path("null")):
        raise SystemExit("the null finalists do not belong to the null selection")
    return selects, finalists


def sample_size(sd: float) -> int:
    t = stats.t_quantile(0.5 + SAMPLE_SIZE["level"] / 2, SAMPLE_SIZE["pilot_df"])
    n = math.ceil((t * sd / SAMPLE_SIZE["half_width"]) ** 2)
    return min(max(n, SAMPLE_SIZE["min"]), SAMPLE_SIZE["max"])


# --- pilot ------------------------------------------------------------------------------------------------------------


def command_pilot(args: argparse.Namespace) -> int:
    source, started = s6.run_digest(), time.perf_counter()
    selects, finalists = load_calibration(source)
    arms = arm_plan(selects["main"], selects["null"], finalists["main"], finalists["null"])
    condition = main_condition()
    episodes = list(range(PILOT["episodes"]))
    runs = s6.run_pool(arm_tasks(arms, condition, s6.NAMESPACES["pilot"], episodes), args.workers)
    s6.run_unchanged(source)
    costs: dict = {}
    for r in runs:
        costs.setdefault(r["key"][0], {})[r["key"][1]] = r["cost"]
    diff = lambda a, b: [costs[a][e] - costs[b][e] for e in episodes]
    primary_sd = stats.mean_interval(diff(*PRIMARY)).sd
    n = sample_size(primary_sd)
    t_secondary = stats.t_quantile(1 - 0.05 / len(SECONDARY) / 2, n - 1)
    secondary = {f"{a} - {b}": {"sd": stats.mean_interval(diff(a, b)).sd,
                                "expected_half_width": t_secondary * stats.mean_interval(diff(a, b)).sd / math.sqrt(n)}
                 for a, b in SECONDARY}
    document = {"namespace": s6.NAMESPACES["pilot"], "episodes": episodes, "run_sha256": source, "arms": sorted(arms),
                "runs": len(runs), "primary_sd": primary_sd, "secondary": secondary, "sample_size_rule": SAMPLE_SIZE,
                "episodes_needed": n, "p_dagger": finalists["main"]["p_dagger"],
                "per_run_wall_s": s3._mean(r["wall_s"] for r in runs),
                "throughput_runs_per_s": len(runs) / (time.perf_counter() - started),
                "wall_s": time.perf_counter() - started, "workers": args.workers,
                "peak_worker_memory_mb": max((r["peak_memory_mb"] or 0) for r in runs), **s6.environment(),
                "costs": costs}
    content = lp.write_gz(PILOT_PATH, document)
    print(f"sd(J_S - J_Q) {primary_sd:.5f} -> held-out episodes {n}; secondary sd "
          f"{ {k: round(v['sd'], 5) for k, v in secondary.items()} }")
    print(f"pilot {len(runs)} runs in {document['wall_s']:.0f} s -> {PILOT_PATH} (content sha256 {content[:16]})")
    return 0


# --- protocol ---------------------------------------------------------------------------------------------------------


def input_files() -> dict:
    paths = {"profile": s6.PROFILE_PATH, "antecedent_plan": s6.ANTECEDENT_PLAN_PATH,
             "antecedent": s6.ANTECEDENT_PATH, "pilot": PILOT_PATH}
    for side in ("main", "null"):
        paths[f"train_{side}"] = s6.train_path(side)
        paths[f"select_{side}"] = s6.select_path(side)
        paths[f"finalists_{side}"] = s6.finalists_path(side)
    return {name: {"path": str(path).replace("\\", "/"), "sha256": sha256_file(path)} for name, path in paths.items()}


def build_protocol(selects: dict, finalists: dict, pilot: dict, antecedent: dict, *, commit: str) -> dict:
    arms = arm_plan(selects["main"], selects["null"], finalists["main"], finalists["null"])
    n = pilot["episodes_needed"]
    return {
        "study": "STUDY-006", "kind": "frozen protocol", "design": "docs/protocols/STUDY-006-design.md",
        "condition": main_condition(), "p_dagger": finalists["main"]["p_dagger"], "arms": arms,
        "arm_order": sorted(arms),
        "antecedent": {"main": antecedent["main"], "verdict": antecedent["conditions"][s6.MAIN]["antecedent"],
                       "parts": antecedent["conditions"][s6.MAIN]["parts"], "h2_judged": antecedent["h2_judged"]},
        "heldout": {"namespace": s6.NAMESPACES["heldout"], "episodes": [0, n], "chunk_episodes": CHUNK_EPISODES,
                    "unit": "whole episode", "stopping": "fixed sample size, no interim look"},
        "inference": {
            "primary": {"D": "E[J(S) - J(Q)]", "interval": "two-sided paired t at 95%",
                        "reading": "lower > delta_J supports H2 (only with a covered antecedent at x32; otherwise the "
                                   "gain is stated to exceed delta_J at this condition); upper < delta_J excludes an "
                                   "engineering gain; otherwise undecided; and against zero, upper <= 0 excludes a "
                                   "strict improvement, lower > 0 supports one",
                        "delta_J": s6.DELTA_J,
                        "bootstrap": {"resamples": 10000, "seed": ["study006", "D"],
                                      "rule": "the episode bootstrap at the same level is reported beside the t "
                                              "interval"}},
            "secondary": {"contrasts": [f"E[J({a}) - J({b})]" for a, b in SECONDARY],
                          "interval": "two-sided paired t at 1 - 0.05/3 each, simultaneous by Bonferroni"},
            "descriptive": "S - R (resource only), the other budget winners against S, the anchors, progressive "
                           "shares, processor skips, wasted refinement time, registered broadcasts, airtime, delivery "
                           "and delay; nominal 95% intervals without correction",
            "failures": "a missing, duplicate, misfiled or failed run, or a non-finite cost, stops the analysis"},
        "sample_size": {"rule": SAMPLE_SIZE, "pilot_sd": pilot["primary_sd"], "episodes": n},
        "budget": s6.BUDGET, "namespaces": s6.NAMESPACES, "new_grid": s6.NEW_GRID, "old_grid": s6.OLD_GRID,
        "inputs": {"run_sha256": s6.run_digest(), "source_sha256": source_digest(), "source_commit": commit,
                   "files": input_files()},
    }


def command_freeze(args: argparse.Namespace) -> int:
    source = s6.run_digest()
    selects, finalists = load_calibration(source)
    pilot = lp.read_gz(PILOT_PATH)
    if pilot["run_sha256"] != source:
        raise SystemExit("the code changed since the pilot")
    paths = [PILOT_PATH, s6.ANTECEDENT_PATH, s6.ANTECEDENT_PLAN_PATH] + [
        f(side) for side in ("main", "null") for f in (s6.train_path, s6.select_path, s6.finalists_path)]
    if not s3.committed(*paths):
        raise SystemExit("commit the calibration before freezing")
    protocol = build_protocol(selects, finalists, pilot, read_json(s6.ANTECEDENT_PATH), commit=s3.git("rev-parse", "HEAD"))
    write_json(PROTOCOL_PATH, protocol)
    print(f"protocol -> {PROTOCOL_PATH}: {len(protocol['arms'])} arms x {protocol['heldout']['episodes'][1]} episodes; "
          f"p† = {protocol['p_dagger']}")
    return 0


def load_protocol(require_commit: bool, path: Path = PROTOCOL_PATH) -> tuple[dict, str]:
    protocol = read_json(path)
    if require_commit and not s3.committed(path):
        raise SystemExit("commit the protocol before the held-out runs")
    if s6.run_digest() != protocol["inputs"]["run_sha256"]:
        raise SystemExit("the code that runs episodes is not the frozen code")
    for name, entry in protocol["inputs"]["files"].items():
        if sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise SystemExit(f"input {name} is not the frozen one")
    return protocol, sha256_file(path)


# --- chunked runs -----------------------------------------------------------------------------------------------------


def run_chunked(tasks_of_chunk, chunks: list, label: str, protocol_sha: str, workers: int, chunk_dir: Path) -> list:
    """Run each chunk's tasks once; a saved chunk is reused only under the same full task list, code and protocol."""
    source = s6.run_digest()
    results, started = [], time.perf_counter()
    for index, chunk in enumerate(chunks):
        tasks = tasks_of_chunk(chunk)
        path = chunk_dir / f"{label}-{index:04d}.json.gz"
        chunk_results = s6.cached_pool(path, tasks, workers, source, extra=protocol_sha)
        for r, t in zip(chunk_results, tasks):
            if r["key"] != t["key"]:
                raise RuntimeError(f"{label}: a saved chunk is out of order at {t['key']}")
            r["method_sha256"] = digest(t["method"])
        results += chunk_results
        print(f"{label}: chunk {index + 1}/{len(chunks)} done, {time.perf_counter() - started:.0f} s", flush=True)
    return results


def write_records(results: list, protocol_sha: str, label: str, out: Path, scope: dict) -> dict:
    """Group the runs by arm and write one record file and a manifest of what it holds."""
    arms: dict = {}
    failed, memory, wall = 0, 0.0, 0.0
    for r in results:
        arm, e = r["key"][0], r["key"][1]
        record = {"episode": e, "status": r["status"], "method_sha256": r["method_sha256"], "wall_s": r["wall_s"],
                  "peak_memory_mb": r["peak_memory_mb"]}
        if r["status"] == "ok":
            record.update({k: r[k] for k in RECORD_KEYS if k in r})
        else:
            record["error"] = r["error"]
            failed += 1
        arms.setdefault(arm, []).append(record)
        memory = max(memory, r["peak_memory_mb"] or 0)
        wall += r["wall_s"]
    arms = {arm: sorted(records, key=lambda r: r["episode"]) for arm, records in sorted(arms.items())}
    document = {"protocol_sha256": protocol_sha, "run_sha256": s6.run_digest(), "label": label, **scope, "arms": arms}
    path = out / f"{label}.json.gz"
    content = lp.write_gz(path, document)
    manifest = {"protocol_sha256": protocol_sha, "run_sha256": s6.run_digest(), "source_sha256": source_digest(),
                "head_commit": s3.git("rev-parse", "HEAD"), "label": label, **scope, "runs": len(results),
                "failed_runs": failed, "run_wall_s_total": wall, "peak_worker_memory_mb": memory, **s6.environment(),
                "file": {"path": path.name, "file_sha256": sha256_file(path), "content_sha256": content,
                         "outcomes_sha256": {arm: digest([{k: r.get(k) for k in ("episode", "status", "cost", "ledger",
                                                                                "counts")} for r in records])
                                             for arm, records in arms.items()}}}
    write_json(out / f"{label}-manifest.json", manifest)
    return manifest


def command_heldout(args: argparse.Namespace) -> int:
    protocol, protocol_sha = load_protocol(require_commit=not args.allow_uncommitted)
    first, last = protocol["heldout"]["episodes"]
    size = protocol["heldout"]["chunk_episodes"]
    chunks = [list(range(e, min(e + size, last))) for e in range(first, last, size)]
    started = time.perf_counter()
    results = run_chunked(lambda part: arm_tasks(protocol["arms"], protocol["condition"],
                                                 protocol["heldout"]["namespace"], part),
                          chunks, "heldout", protocol_sha, args.workers, s6.RUNS_DIR / "heldout_chunks")
    manifest = write_records(results, protocol_sha, "heldout", HELDOUT_DIR,
                             {"namespace": protocol["heldout"]["namespace"], "episodes": [first, last]})
    print(f"{manifest['runs']} held-out runs, {manifest['failed_runs']} failed, {time.perf_counter() - started:.0f} s")
    return 0


def register(commands) -> None:
    parser = commands.add_parser("pilot", help="size the held-out sample")
    parser.add_argument("--workers", type=int, default=8)
    parser.set_defaults(run=command_pilot)
    parser = commands.add_parser("freeze", help="write the protocol from the committed calibration")
    parser.set_defaults(run=command_freeze)
    parser = commands.add_parser("heldout", help="run the frozen held-out plan in resumable chunks")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.set_defaults(run=command_heldout)
