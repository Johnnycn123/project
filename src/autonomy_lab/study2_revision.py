"""STUDY-002 revision after the review of 2026-12-08: corrections and the comparison under the routing contract.

The frozen protocol, its held-out records and its results stay as they were. Decision 0005 asks for three
kinds of evidence, kept apart here:

* Results computed directly from the frozen records: design A's cells, masses and verdicts (with the light
  level of the image named augmented information, and the legal coarse strata merged from the same
  branches), the policy contrasts of the frozen rule families, and the frozen fixed-prefix redraw as it was
  recorded. ``study2.analyze`` recomputes them with the corrected analysis entry.
* Results affected by an implementation fix: every fixed-prefix redraw drew its first new background
  microsecond with twice its probability. ``heldout --stages full-history`` reruns that stage of the frozen
  design with the corrected code: the same namespace, decisions, keys and procedure.
* Comparisons that need new, independent held-out episodes: rule families that read only the routing
  contract (the leader's own history and whether its image is dark), with the paid quantized feedback and
  an equal-length empty broadcast given the same features, search budget and opportunities.
  ``tune`` selects them on the calibration episodes, ``freeze`` writes the revision protocol, and
  ``heldout --stages policies`` runs them in the namespace study002-revision.

``analyze`` writes studies/study_002/revision/results.json from the committed records; ``tables`` and
``figures`` render it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import conditional as c
from . import conditional_stats as cs
from . import study2 as s2
from . import svgplot
from .fleet import Method, Policy
from .numeric import ordered_sum
from .study import (PROFILE_PATH, _peak_memory_mb, config_for, config_to_dict, git, read_json, sha256_file,
                    source_digest, unchanged, write_json)

REVISION_DIR = s2.REVISION_DIR
PROTOCOL_PATH = REVISION_DIR / "protocol.json"
TUNING_PATH = REVISION_DIR / "tuning.json"
HELDOUT_DIR = REVISION_DIR / "heldout"
RESULTS_PATH = REVISION_DIR / "results.json"
NAMESPACE = "study002-revision"
STAGES = ("full-history", "policies")

# The legal history key: the leader's group, then its smoothed grant delay against the frozen 700 us, whether
# its latest grant waited behind other frames (the minimum grant delay is 248 us), whether a transaction of
# its own is outstanding, and whether its last acknowledgement is at least 3000 us old (the slow_cpu
# calibration median). Two histories of one coarse stratum differ in the last three.
HISTORY_CUTS = [["smoothed_delay_us", [700.0]], ["last_delay_us", [300.0]], ["outstanding", [1.0]],
                ["since_ack_us", [3000.0]]]

FAMILIES = [
    {"name": "history_silent", "feedback": "silent", "split": "", "oracle": False, "thresholds_us": [],
     "diagnostic": False, "reads": "the legal history key; no broadcast"},
    {"name": "history_uninformative", "feedback": "uninformative", "split": "", "oracle": False,
     "thresholds_us": [], "diagnostic": False,
     "reads": "the legal history key while the arbiter broadcasts before every sample a constant symbol of the "
              "quantized broadcast's length, charged on the channel: the paid broadcast's airtime without its "
              "content"},
    {"name": "history_quantized", "feedback": "quantized", "split": "symbol", "oracle": False,
     "thresholds_us": [1000], "diagnostic": False,
     "reads": "the legal history key and the latest broadcast symbol: whether the registered remaining airtime "
              "is at least 1000 us when the broadcast starts, charged on the channel"},
    {"name": "history_free_q", "feedback": "silent", "split": "queue", "oracle": True, "thresholds_us": [],
     "diagnostic": True,
     "reads": "the legal history key and the true backlog class at the decision at no airtime; a diagnostic of "
              "this family, not an upper bound"},
]

CONTRASTS = [
    ["history_silent", "always_precise", "legal-history rule vs always precise"],
    ["history_uninformative", "always_precise", "equal-length empty broadcast vs always precise"],
    ["history_quantized", "always_precise", "paid quantized feedback vs always precise"],
    ["history_quantized", "history_silent", "net gain of paid feedback over the legal-history rule"],
    ["history_quantized", "history_uninformative", "content gain at equal airtime, features and budget"],
    ["history_uninformative", "history_silent", "what the broadcast costs, each with its own selected table"],
    ["history_free_q", "history_silent", "diagnostic: the free true-backlog class over the legal-history rule"],
]

BUDGET = {"tuning_episodes": 60, "candidates": 12, "policy_episodes": 400, "verify_episodes": 10}

DEFINITIONS = {
    "information_contract": "decision 0005: at a routing decision the leader knows its identity (its group), "
                            "its clock, the history it has received or produced (its grant delays, feedback "
                            "symbols, grants, acknowledgements and transaction state), its processor backlog and "
                            "whether the current image is dark. The simulated light level of a non-dark image is "
                            "augmented information: the frozen strata and table rules read it, the revision's "
                            "rules do not",
    "coarse_strata": "group x smoothed grant delay below or at least 700 us: the frozen strata with the light level "
                     "merged out. Design A drew one branch per fine cell and episode, so an episode's estimated "
                     "sum over a coarse cell is the sum over its fine cells of opportunities times D, and the "
                     "ratio over episodes estimates the coarse mean with the episode as the unit",
    "fixed_prefix_redraw": "the frozen full-history construction redraws the unseen world after the leader's "
                           "latest registration while keeping its view and history and a fixed extra world state "
                           "Z: the hidden past, the zone maps, the other groups' earlier frames and every "
                           "disturbance up to the decision. Its statuses are detections of this procedure under "
                           "that Z. E[D | H, Q] for the legal history H alone integrates Z over its conditional "
                           "law given H and Q, which no redraw here samples: the natural rate at which the hidden "
                           "queue overturns the expected ranking given H is not identified",
    "redraw_correction": "the corrected redraw restarts the background stream at T + 1 us, where T is the last "
                         "kept microsecond, and records arrivals at int(t); the frozen redraw restarted at T and "
                         "moved arrivals before T + 1 to T + 1, doubling the first new microsecond's probability. "
                         "The stage reruns the frozen design: the same namespace, decisions, keys, quotas, cap and "
                         "batches",
    "families": "four families of equal budget read the legal history key, a rule going fast exactly at the "
                "first k keys ranked by their calibration mean D (most favourable to fast first), k = 0..11; the "
                "quantized family adds the broadcast symbol to the key (ranked with the registered backlog at the "
                "decision in its place, since the calibration baselines broadcast nothing), the uninformative "
                "family pays the same airtime for a constant symbol, and the free-queue family is a diagnostic. "
                "The candidate with the lowest mean J over calibration episodes 0..59 is selected",
    "policies": "selected rules run whole held-out episodes 0..399 of namespace study002-revision, every "
                "broadcast charged, paired by scenario with always precise, which runs the frozen baseline. A rule "
                "whose signature an earlier rule has is run on episodes 0..9 and reused if every outcome is "
                "identical; the verification keeps the outcomes",
    "policy_verdicts": "a paired contrast J(reference) - J(rule) is practically equivalent when its 95% t "
                       "interval lies within (-0.05, 0.05), a gain when its lower bound exceeds 0, a loss when its "
                       "upper bound is below 0, inconclusive otherwise",
    "failures": "a run that raises or yields no finite cost is kept as a failed record and makes its condition "
                "incomplete, as in the frozen protocol",
    "impact": "direct: recomputed from the frozen records by the corrected analysis entry. Implementation fix: "
              "rerun of the same frozen design with corrected code. New held-out sample: a comparison frozen "
              "here and run on episodes no earlier stage used",
}


# --- rule families under the routing contract -----------------------------------------------------------


def _cuts() -> tuple:
    return tuple((name, tuple(float(x) for x in cuts)) for name, cuts in HISTORY_CUTS)


PROBE = Policy("history_table", history_cuts=_cuts())


def family_method(family: dict, fast_keys, k: int) -> dict:
    policy = Policy("history_table", threshold=1000.0 if family["split"] == "queue" else 0.0,
                    fast_keys=tuple(fast_keys), split=family["split"], history_cuts=_cuts())
    return Method(f"{family['name']}_{k}", False, family["feedback"], policy, tuple(family["thresholds_us"]), 0,
                  family["oracle"]).describe()


def family_key(decision: dict, family: dict, threshold_us: int = 1000) -> str:
    """The key a family's table reads at a recorded silent-baseline decision. The quantized family's symbol is
    approximated by the registered backlog at the decision, as in the frozen families; it only ranks keys."""
    key = PROBE.table_key(c.local_view(decision))
    if family["split"] == "symbol":
        key += f"|symbol:{int(decision['backlog']['registered_us'] >= threshold_us)}"
    elif family["split"] == "queue":
        key += "|" + c.backlog_class(decision["backlog"]["total_us"], threshold_us)
    return key


def rank_keys(rows: list[dict], family: dict, window: int) -> list[dict]:
    groups = {}
    for row in rows:
        groups.setdefault(family_key(row, family), []).append(row["D"][str(window)])
    ranked = [{"key": k, "mean_D": ordered_sum(v) / len(v), "rows": len(v)} for k, v in groups.items()]
    return sorted(ranked, key=lambda item: (item["mean_D"], item["key"]))


def command_tune(args: argparse.Namespace) -> int:
    source, started = source_digest(), time.perf_counter()
    episodes = list(range(BUDGET["tuning_episodes"]))
    window = s2.DESIGN["window"]
    document = {"families": FAMILIES, "history_cuts": HISTORY_CUTS, "budget": BUDGET, "namespace": s2.CALIBRATION,
                "episodes": episodes, "window": window, "source_sha256": source, "conditions": {}}
    total = 0
    for condition in args.conditions:
        config = config_for(condition)
        path = s2.STUDY_DIR / "calibration" / f"{condition}.json"
        calibration = read_json(path)
        families, tasks = {}, []
        for family in FAMILIES:
            ranked = rank_keys(calibration["rows"], family, window)
            entries = []
            for k in range(BUDGET["candidates"]):
                keys = [item["key"] for item in ranked[:k]]
                method = family_method(family, keys, k)
                entries.append({"k": k, "fast_keys": keys, "method": method})
                tasks += [{"key": (family["name"], k, e), "config": config_to_dict(config), "namespace": s2.CALIBRATION,
                           "condition": condition, "episode": e, "method": method, "record": False} for e in episodes]
            families[family["name"]] = {"ranking": ranked, "candidates": entries}
        runs = {r["key"]: r for r in c.run_pool(tasks, args.workers, PROFILE_PATH)}
        total += len(tasks)
        for name, entry in families.items():
            for candidate in entry["candidates"]:
                mine = [runs[(name, candidate["k"], e)] for e in episodes]
                candidate["costs"] = [r["cost"] for r in mine]
                candidate["mean_J"] = ordered_sum(candidate["costs"]) / len(mine)
                candidate["resources"] = s2.resources(mine)
            entry["selected"] = min(entry["candidates"], key=lambda x: (x["mean_J"], x["k"]))["k"]
        baseline = [calibration["baseline_costs"][str(e)] for e in episodes]
        empty = {name: entry["candidates"][0]["costs"] for name, entry in families.items()}
        checks = {"empty_silent_table_is_the_baseline": empty["history_silent"] == baseline,
                  "empty_free_table_is_the_baseline": empty["history_free_q"] == baseline,
                  "empty_broadcast_tables_coincide": empty["history_uninformative"] == empty["history_quantized"]}
        if not all(checks.values()):
            raise RuntimeError(f"{condition}: an empty table does not reproduce its equivalent rule: {checks}")
        document["conditions"][condition] = {"calibration_sha256": sha256_file(path), "baseline_costs": baseline,
                                             "families": families, "checks": checks}
        print(condition, "checks", checks)
        for name, entry in families.items():
            best = entry["candidates"][entry["selected"]]
            print(f"  {name:22s} selected k = {best['k']:2d} mean J {best['mean_J']:.5f} (k = 0: "
                  f"{entry['candidates'][0]['mean_J']:.5f}) keys {best['fast_keys']}")
    unchanged(source)
    document.update(runs=total, wall_s=time.perf_counter() - started, workers=args.workers)
    write_json(Path(args.out), document)
    return 0


# --- the revision protocol ------------------------------------------------------------------------------


def build_protocol(tuning: dict, tuning_sha: str, original: dict, original_sha: str, *, workers: int,
                   memory_limit_mb: int) -> dict:
    policies, order = {}, {}
    for condition in original["conditions"]:
        families = tuning["conditions"][condition]["families"]
        policies[condition] = {}
        for family in FAMILIES:
            entry = families[family["name"]]
            chosen = entry["candidates"][entry["selected"]]
            policies[condition][family["name"]] = {"k": chosen["k"], "fast_keys": chosen["fast_keys"],
                                                   "method": chosen["method"], "tuning_mean_J": chosen["mean_J"],
                                                   "diagnostic": family["diagnostic"]}
        order[condition] = [family["name"] for family in FAMILIES]
    # Resources from the frozen stages: the corrected redraw repeats the frozen full-history stage, and the
    # policy stage runs at most always precise and every distinct selected rule over every episode.
    frozen_redraw = {condition: read_json(s2.HELDOUT_DIR / f"{condition}_full_history.json") for condition in original["conditions"]}
    per_run = tuning["wall_s"] * tuning["workers"] / tuning["runs"]
    distinct = {condition: len({json.dumps(s2.rule_signature(p["method"])) for p in policies[condition].values()})
                for condition in original["conditions"]}
    planned = {condition: {"redraw_runs_about": frozen_redraw[condition]["runs"],
                           "policy_runs_at_most": (1 + distinct[condition]) * BUDGET["policy_episodes"]}
               for condition in original["conditions"]}
    estimate = sum(frozen_redraw[condition]["run_wall_s"] / workers + planned[condition]["policy_runs_at_most"] * per_run
                   / workers for condition in original["conditions"])
    audit = s2.REVISION_DIR / "audit"
    return {
        "study": "STUDY-002", "part": "revision", "schema_version": 1,
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision": "docs/decisions/0005-history-information.md", "review": "docs/reviews/STUDY-002-evidence.md",
        "original_protocol_sha256": original_sha, "conditions": original["conditions"],
        "main_condition": original["main_condition"], "control_condition": original["control_condition"],
        "configs": original["configs"], "baseline": original["baseline"], "design": original["design"],
        "stages": {"full-history": {"namespace": original["heldout"]["namespace"],
                                    "episodes": original["heldout"]["full_history"]["episodes"],
                                    "what": "the frozen fixed-prefix redraw rerun with the corrected code"},
                   "policies": {"namespace": NAMESPACE, "episodes": [0, BUDGET["policy_episodes"]],
                                "verify_episodes": BUDGET["verify_episodes"],
                                "what": "the rule families under the routing contract on new held-out episodes"}},
        "history_cuts": HISTORY_CUTS, "families": FAMILIES, "policies": policies, "rule_order": order,
        "contrasts": CONTRASTS, "budget": BUDGET, "metric": {"name": "J", "delta_J": s2.DELTA_J},
        "definitions": DEFINITIONS,
        "inputs": {"source_sha256": source_digest(), "source_commit": git("rev-parse", "HEAD"),
                   "profile_sha256": sha256_file(PROFILE_PATH), "profile_version": read_json(PROFILE_PATH)["version"],
                   "study_001_protocol_sha256": sha256_file(s2.STUDY_001_PROTOCOL), "tuning_sha256": tuning_sha,
                   "original_source_sha256": original["inputs"]["source_sha256"],
                   "calibration_sha256": {name: sha256_file(s2.STUDY_DIR / "calibration" / name)
                                          for name in ("slow_cpu.json", "poisson.json")},
                   "audit_sha256": {path.name: sha256_file(path) for path in sorted(audit.glob("*.json"))}},
        "resources": {"workers": workers, "memory_limit_mb": memory_limit_mb, "tuning_per_run_wall_s": per_run,
                      "planned_runs": planned, "heldout_wall_estimate_s": estimate},
        "analysis_entry": ["python -B tools/run_study2_revision.py heldout",
                           "python -B tools/run_study2_revision.py analyze",
                           "python -B tools/run_study2_revision.py tables",
                           "python -B tools/run_study2_revision.py figures"],
    }


def command_freeze(args: argparse.Namespace) -> int:
    tuning_path = Path(args.tuning)
    tuning = read_json(tuning_path)
    if tuning["source_sha256"] != source_digest():
        raise ValueError("the code changed since tuning; tune again before freezing")
    if tuning["families"] != FAMILIES or tuning["history_cuts"] != HISTORY_CUTS or tuning["budget"] != BUDGET:
        raise ValueError("the tuning ran other families")
    if not args.allow_uncommitted and git("status", "--porcelain", "--", "src", "tools", str(PROFILE_PATH)):
        raise ValueError("commit the code and the profile before freezing")
    original = read_json(s2.PROTOCOL_PATH)
    protocol = build_protocol(tuning, sha256_file(tuning_path), original, sha256_file(s2.PROTOCOL_PATH),
                              workers=args.workers, memory_limit_mb=args.memory_limit_mb)
    write_json(PROTOCOL_PATH, protocol)
    print(f"protocol -> {PROTOCOL_PATH} sha256 {sha256_file(PROTOCOL_PATH)}; held-out estimate "
          f"{protocol['resources']['heldout_wall_estimate_s'] / 60:.0f} min at {args.workers} workers")
    return 0


def stage_view(protocol: dict, stage: str) -> dict:
    """The revision protocol seen by one stage, in the shape the frozen stage functions read."""
    view = {key: protocol[key] for key in ("design", "configs", "conditions", "baseline")}
    view["inputs"] = {"source_sha256": protocol["inputs"]["source_sha256"]}
    plan = protocol["stages"][stage]
    if stage == "full-history":
        view["heldout"] = {"namespace": plan["namespace"], "full_history": {"episodes": plan["episodes"]}}
    else:
        view["heldout"] = {"namespace": plan["namespace"],
                           "policies": {"episodes": plan["episodes"], "verify_episodes": plan["verify_episodes"]}}
        view["policies"] = {condition: {name: protocol["policies"][condition][name]
                                        for name in protocol["rule_order"][condition]}
                            for condition in protocol["conditions"]}
        view["rule_order"] = protocol["rule_order"]
        view["contrasts"] = protocol["contrasts"]
    return view


def load_protocol(require_commit: bool) -> tuple[dict, str, dict]:
    protocol = read_json(PROTOCOL_PATH)
    commits = {"freeze_commit": None, "head_commit": None}
    if require_commit:
        if git("status", "--porcelain", "--", str(PROTOCOL_PATH), str(PROFILE_PATH), "src", "tools"):
            raise ValueError("commit the revision protocol, the profile and the code before running held-out episodes")
        commits["freeze_commit"] = git("log", "-n", "1", "--format=%H", "--", str(PROTOCOL_PATH))
        if not commits["freeze_commit"]:
            raise ValueError("the revision protocol has never been committed")
        commits["head_commit"] = git("rev-parse", "HEAD")
    if source_digest() != protocol["inputs"]["source_sha256"]:
        raise ValueError("the code differs from the code the revision protocol froze")
    if sha256_file(PROFILE_PATH) != protocol["inputs"]["profile_sha256"]:
        raise ValueError("the profile differs from the one the revision protocol froze")
    for condition in protocol["conditions"]:
        if config_to_dict(config_for(condition)) != protocol["configs"][condition]:
            raise ValueError(f"the {condition} configuration differs from the frozen one")
    return protocol, sha256_file(PROTOCOL_PATH), commits


def command_heldout(args: argparse.Namespace) -> int:
    protocol, sha, commits = load_protocol(not args.allow_uncommitted)
    run_stages(protocol, sha, commits, args.conditions, args.stages, args.workers, Path(args.out))
    return 0


def run_stages(protocol: dict, sha: str, commits: dict, conditions, stages, workers: int, out: Path) -> None:
    source = protocol["inputs"]["source_sha256"]
    for condition in conditions:
        for stage in stages:
            view = stage_view(protocol, stage)
            run_id, started = uuid.uuid4().hex, time.perf_counter()
            head = {"study": "STUDY-002", "part": "revision", "stage": stage, "condition": condition,
                    "namespace": view["heldout"]["namespace"], "protocol_sha256": sha, "source_sha256": source,
                    "run_id": run_id, **commits}
            print(f"{condition} {stage} ...", flush=True)
            if stage == "full-history":
                records, stats = s2.run_full_history(view, condition, workers)
            else:
                records, stats, verification = s2.run_policies(view, condition, workers, out)
                head["verification"] = verification
            unchanged(source)
            head.update(wall_s=time.perf_counter() - started, workers=workers, runs=len(stats),
                        failed_runs=sum(s["status"] != "ok" for s in stats),
                        run_wall_s=ordered_sum(s["wall_s"] for s in stats),
                        peak_worker_memory_mb=max((s["peak_memory_mb"] or 0) for s in stats) if stats else None,
                        parent_peak_memory_mb=_peak_memory_mb())
            path = out / f"{condition}_{stage.replace('-', '_')}.json"
            write_json(path, dict(head, records=records), records_key="records")
            print(f"{condition} {stage}: {len(stats)} runs, {head['failed_runs']} failed, {head['wall_s']:.0f} s -> "
                  f"{path}", flush=True)


def command_dry_run(args: argparse.Namespace) -> int:
    """Rehearse the revision before freezing it: a protocol whose silent and quantized rules take one fast key
    (so they run) and whose others are empty (so reuse and its verification run too), the corrected redraw of
    the frozen design's first decisions with small quotas, and the policy stage on spare calibration
    episodes; then the analysis, the tables and the figures, all under ``--out``."""
    out = Path(args.out)
    original = read_json(s2.PROTOCOL_PATH)
    tuning = {"wall_s": 1.0, "workers": 1, "runs": 1, "conditions": {}}
    for condition in original["conditions"]:
        rows = read_json(s2.STUDY_DIR / "calibration" / f"{condition}.json")["rows"]
        families = {}
        for family in FAMILIES:
            keys = ([item["key"] for item in rank_keys(rows, family, s2.DESIGN["window"])[:1]]
                    if family["name"] in ("history_silent", "history_quantized") else [])
            families[family["name"]] = {"selected": 0, "candidates": [
                {"k": len(keys), "fast_keys": keys, "method": family_method(family, keys, len(keys)), "mean_J": None}]}
        tuning["conditions"][condition] = {"families": families}
    protocol = build_protocol(tuning, "rehearsal", original, sha256_file(s2.PROTOCOL_PATH), workers=args.workers,
                              memory_limit_mb=4096)
    protocol["design"] = dict(protocol["design"], full_history=dict(protocol["design"]["full_history"], accepted=6,
                                                                    quota=3, cap=12, batch=6, min_draws=3))
    protocol["stages"]["full-history"]["episodes"] = [0, args.decisions]
    protocol["stages"]["policies"].update(namespace=s2.CALIBRATION, episodes=[args.first, args.first + args.episodes],
                                          verify_episodes=2)
    write_json(out / "protocol.json", protocol)
    sha = sha256_file(out / "protocol.json")
    run_stages(protocol, sha, {"freeze_commit": None, "head_commit": None}, original["conditions"], STAGES,
               args.workers, out)
    results = analyze_revision(protocol, sha, REVISION_DIR / "audit", out)
    write_json(out / "results.json", results)
    (out / "tables.md").write_text(render_tables(results), encoding="utf-8", newline="\n")
    command_figures(argparse.Namespace(results=str(out / "results.json"), out=str(out / "figures")))
    print(f"rehearsal -> {out}")
    return 0


# --- analysis --------------------------------------------------------------------------------------------


def compare_redraws(frozen: dict, corrected: dict, before: dict, after: dict) -> dict:
    """The frozen and the corrected fixed-prefix redraw of the same decisions. The chosen decisions come from
    the baselines, which never redraw, so they must coincide; what changed is every redrawn world."""
    old = {r["episode"]: r for r in frozen["records"]}
    new = {r["episode"]: r for r in corrected["records"]}
    if not set(new) <= set(old):
        raise cs.IntegrityError("the corrected redraw covers decisions the frozen one does not")
    keys = ("group", "tick", "bin", "identity", "original_backlog", "lacking_registration")
    moved = [e for e in sorted(new) if old[e]["status"] == "ok" and new[e]["status"] == "ok"
             and any(old[e].get(k) != new[e].get(k) for k in keys)]
    if moved:
        raise cs.IntegrityError(f"the corrected redraw chose other decisions, first {moved[:3]}")
    rows_before, rows_after = before["rows"], after["rows"]
    common = sorted(set(rows_before) & set(rows_after), key=int)
    transitions = {}
    for e in common:
        key = f"{rows_before[e]['status']} -> {rows_after[e]['status']}"
        transitions[key] = transitions.get(key, 0) + 1
    shifts = {q: [rows_after[e]["cells"][q]["mean"] - rows_before[e]["cells"][q]["mean"] for e in common
                  if rows_before[e]["cells"][q]["mean"] is not None and rows_after[e]["cells"][q]["mean"] is not None]
              for q in ("low", "high")}
    return {"decisions": len(common), "status_transitions": transitions,
            "counts": {"before": before["counts"], "after": after["counts"]},
            "overall_counts": {"before": before["overall_counts"], "after": after["overall_counts"]},
            "contrast": {"before": before["contrast"], "after": after["contrast"]},
            "acceptance": {"before": before["acceptance"], "after": after["acceptance"]},
            "class_mean_shift": {q: {"decisions": len(v), "mean": ordered_sum(v) / len(v) if v else None,
                                     "largest": max(v, key=abs) if v else None} for q, v in shifts.items()}}


def leaves_compared(old, new, path=()) -> dict:
    """How many leaves of a frozen result reappear unchanged in its recomputation, and which differ."""
    out = {"identical": 0, "different": [], "missing": []}

    def walk(a, b, at):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in a:
                if k in b:
                    walk(a[k], b[k], at + (k,))
                else:
                    out["missing"].append("/".join(map(str, at + (k,))))
        elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, at + (i,))
        elif a == b:
            out["identical"] += 1
        else:
            out["different"].append("/".join(map(str, at)))

    walk(old, new, tuple(path))
    return out


def _optional(path: Path):
    return read_json(path) if path.exists() else None


def analyze_revision(protocol: dict, protocol_sha: str, audit_dir: Path = REVISION_DIR / "audit",
                     heldout_dir: Path = HELDOUT_DIR) -> dict:
    original = read_json(s2.PROTOCOL_PATH)
    original_sha = sha256_file(s2.PROTOCOL_PATH)
    if original_sha != protocol["original_protocol_sha256"]:
        raise cs.IntegrityError("the frozen protocol is not the one the revision protocol names")
    reanalysis = s2.analyze(original, original_sha, s2.HELDOUT_DIR, audit_dir)
    frozen_results = _optional(s2.STUDY_DIR / "results.json")
    results = {"study": "STUDY-002", "part": "revision", "protocol_sha256": protocol_sha,
               "original_protocol_sha256": original_sha, "source_sha256": protocol["inputs"]["source_sha256"],
               "original_source_sha256": original["inputs"]["source_sha256"], "delta_J": s2.DELTA_J,
               "design": protocol["design"], "definitions": protocol["definitions"],
               "recomputation": None if frozen_results is None else {
                   k: (len(v) if isinstance(v, list) else v) for k, v in leaves_compared(frozen_results, reanalysis).items()},
               "conditions": {}}
    redraw_view, policy_view = stage_view(protocol, "full-history"), stage_view(protocol, "policies")
    for condition in protocol["conditions"]:
        frozen = reanalysis["conditions"][condition]
        design_a_document = read_json(s2.HELDOUT_DIR / f"{condition}_design_a.json")
        corrected_document = read_json(Path(heldout_dir) / f"{condition}_full_history.json")
        s2.check_head(corrected_document, protocol_sha, redraw_view, condition, "full-history")
        corrected = s2.analyze_full_history(redraw_view, condition, corrected_document, design_a_document)
        comparison = compare_redraws(read_json(s2.HELDOUT_DIR / f"{condition}_full_history.json"), corrected_document,
                                     frozen["full_history"], corrected)
        policies_document = read_json(Path(heldout_dir) / f"{condition}_policies.json")
        s2.check_head(policies_document, protocol_sha, policy_view, condition, "policies")
        legal = s2.analyze_policies(policy_view, condition, policies_document, None)
        incomplete = frozen["status"] != "complete" or corrected["failed"] or legal["failed"]
        runs = {stage: {k: document.get(k) for k in ("run_id", "freeze_commit", "head_commit", "wall_s", "workers",
                                                     "runs", "failed_runs", "run_wall_s", "peak_worker_memory_mb",
                                                     "parent_peak_memory_mb")}
                for stage, document in (("full-history", corrected_document), ("policies", policies_document))}
        results["conditions"][condition] = {"status": "incomplete" if incomplete else "complete",
                                            "frozen": frozen, "corrected_redraw": corrected,
                                            "redraw_comparison": comparison, "legal_policies": legal, "runs": runs}
    results["evidence"] = {name: _optional(REVISION_DIR / f"{name}.json")
                           for name in ("mechanism", "reproduction", "study001_check")}
    return results


def command_analyze(args: argparse.Namespace) -> int:
    protocol = read_json(Path(args.protocol))
    results = analyze_revision(protocol, sha256_file(Path(args.protocol)), Path(args.audit))
    write_json(Path(args.out), results)
    for condition, entry in results["conditions"].items():
        f, comparison, p = entry["corrected_redraw"], entry["redraw_comparison"], entry["legal_policies"]
        print(f"{condition} ({entry['status']})")
        print(f"  corrected fixed-prefix redraw: detections {f['counts']} (frozen {comparison['counts']['before']}), "
              f"transitions {comparison['status_transitions']}")
        for name, contrast in p["contrasts"].items():
            i = contrast["interval"] or {}
            print(f"  {name:46s} {s2._fmt(i.get('mean'))} [{s2._fmt(i.get('low'))}, {s2._fmt(i.get('high'))}] "
                  f"{contrast['verdict']}" + (" (identical)" if contrast["identical"] else ""))
    print(f"recomputation of the frozen results: {results['recomputation']}")
    print(f"results -> {args.out}")
    return 0


# --- tables and figures ----------------------------------------------------------------------------------


def render_tables(results: dict) -> str:
    recomputation = results.get("recomputation") or {}
    lines = ["# STUDY-002 修订结果表", "",
             f"由 `python -B tools/run_study2_revision.py analyze` 与 `tables` 从提交的回合记录重建。修订协议 SHA-256 "
             f"`{results['protocol_sha256']}`，源码摘要 `{results['source_sha256']}`；冻结协议 "
             f"`{results['original_protocol_sha256']}`，冻结源码 `{results['original_source_sha256']}`。D 为窗口代价差 "
             f"J(快速) − J(精确)，单位为 3 组 × 10 拍阶段代价之和；τ = {results['design']['tau']}。", "",
             "## 影响范围", "",
             "| 结果 | 类别 | 依据 |", "|---|---|---|",
             f"| 设计 A：增广层格均值、判定、质量与可识别范围；单条后缀；积压构成 | 直接复算 | 修正后的分析入口从冻结记录重算；"
             f"冻结结果的 {recomputation.get('identical', '—')} 个字段逐位相同，{recomputation.get('different', '—')} 个不同 |",
             "| 设计 A：合法粗层（组 × 平滑许可时延） | 直接复算（新口径） | 同一批分支按每条代表的机会数合并细光照层 |",
             "| 冻结规则族的整回合对照（增广信息） | 直接复算 | 复用由冻结代码重跑的核对回合重新比对，结果与冻结记录相同 |",
             "| 固定前缀重抽（原“相同完整历史”） | 受实现修正影响 | 首个新微秒概率加倍；修正代码按冻结设计重跑同一批决策 |",
             "| 人为插入申请的机制检查 | 受实现修正影响 | 同样调用重抽；修正代码重跑 |",
             "| 选路契约下的历史规则、等长度空广播与付费反馈 | 需要新的独立留出样本 | 补充冻结后在新命名空间 study002-revision 运行 |",
             "| 仅给定合法历史 H 时的自然翻转率 | 未识别 | 重抽固定了额外世界状态 Z，未按 Z 在 H、Q 下的条件分布积分 |", ""]
    for condition in sorted(results["conditions"], key=lambda x: (x != "slow_cpu", x)):
        entry = results["conditions"][condition]
        frozen = entry["frozen"]
        lines += [f"## {condition}（{'完整' if entry['status'] == 'complete' else '不完整'}）", "",
                  "### 冻结设计 A（直接复算）", ""]
        lines += s2.design_a_lines(frozen["design_a"])
        lines += ["", "### 固定前缀重抽：修正前后", ""] + comparison_lines(entry["redraw_comparison"])
        lines += [""] + s2.redraw_lines(entry["corrected_redraw"], results["design"]["full_history"]["min_draws"])
        lines += ["", "### 冻结规则族（增广信息，直接复算）", ""] + s2.policy_lines(frozen["policies"])[2:]
        lines += ["", "### 选路契约下的规则族（新留出样本 study002-revision）", ""] + s2.policy_lines(entry["legal_policies"])[2:]
        lines.append("")
    return "\n".join(lines)


def comparison_lines(comparison: dict) -> list[str]:
    before, after = comparison["counts"]["before"], comparison["counts"]["after"]
    lines = ["| 检出结论 | 冻结重抽 | 修正重抽 |", "|---|---:|---:|"]
    for status in (cs.CONFIRMED, cs.POSSIBLE, cs.EXCLUDED):
        lines.append(f"| {s2.STATUS_ZH[status]} | {before[status]} | {after[status]} |")
    overall_before, overall_after = comparison["overall_counts"]["before"], comparison["overall_counts"]["after"]
    for verdict in s2.VERDICT_ZH:
        lines.append(f"| 整体 E[D]：{s2.VERDICT_ZH[verdict]} | {overall_before[verdict]} | {overall_after[verdict]} |")
    contrast_before, contrast_after = comparison["contrast"]["before"], comparison["contrast"]["after"]
    acc_before, acc_after = comparison["acceptance"]["before"], comparison["acceptance"]["after"]
    shift = comparison["class_mean_shift"]
    status = {cs.CONFIRMED: "确认", cs.POSSIBLE: "可能", cs.EXCLUDED: "排除"}
    transitions = "；".join(f"{status[a]} → {status[b]} {v}" for (a, b), v in sorted(
        (tuple(k.split(" -> ")), v) for k, v in comparison["status_transitions"].items()))
    lines += ["", f"同一批 {comparison['decisions']} 个决策，选中决策逐项相同。接受率 {s2._num(acc_before['rate'], 3, False)} → "
                  f"{s2._num(acc_after['rate'], 3, False)}；高 Q 减低 Q 的平均差 {s2._num(contrast_before['mean'], 3)}"
                  f"（{contrast_before['decisions']} 个决策）→ {s2._num(contrast_after['mean'], 3)}（{contrast_after['decisions']} 个）。"
                  f"各类均值的平均变化：低 Q {s2._num(shift['low']['mean'], 3)}，高 Q {s2._num(shift['high']['mean'], 3)}。"
                  f"状态转移：{transitions}。"]
    return lines


def legal_cells_figure(results: dict) -> str:
    panels = []
    for condition in sorted(results["conditions"], key=lambda x: (x != "slow_cpu", x)):
        legal = results["conditions"][condition]["frozen"]["design_a"]["legal_strata"]
        rows = []
        for s in legal["strata"]:
            for q, series in (("low", 0), ("high", 1)):
                cell = legal["cells"][f"{s}#{q}"]
                if cell["low"] is None or cell["verdict"] == cs.EMPTY:
                    continue
                rows.append({"label": f"{s2._short(s)} {q}", "mean": cell["mean"], "low": cell["low"],
                             "high": cell["high"], "series": series,
                             "tip": f"{condition} {s} {q}: {cell['mean']:+.3f} [{cell['low']:+.3f}, "
                                    f"{cell['high']:+.3f}], {cell['units']} episodes, {cell['verdict']}"})
        panels.append({"title": f"{condition}: coarse strata under the routing contract", "rows": rows})
    return svgplot.interval_panels(
        panels, title="Conditional expected window cost difference on the legal coarse strata",
        subtitle=f"E[D | S0, Q], S0 = group x smoothed grant delay, the light level merged out of the frozen design-A "
                 f"branches; Bonferroni t intervals across 12 cells; band: within ±tau = {results['design']['tau']}",
        x_label="E[D] (window cost units)", band=results["design"]["tau"],
        legend=[(0, "backlog below 1000 us"), (1, "backlog of at least 1000 us")])


def policies_figure(results: dict) -> str:
    panels = []
    for condition in sorted(results["conditions"], key=lambda x: (x != "slow_cpu", x)):
        entry = results["conditions"][condition]
        for title, part in (("frozen families, augmented information", entry["frozen"]["policies"]),
                            ("routing-contract families, new held-out", entry["legal_policies"])):
            rows = []
            for contrast in part["contrasts"].values():
                i = contrast["interval"]
                if i is None:
                    continue
                label = f"{contrast['rule'].replace('history_', 'h_')} − {contrast['reference'].replace('history_', 'h_')}"
                rows.append({"label": label[:32], "mean": i["mean"], "low": i["low"], "high": i["high"],
                             "series": 3 if contrast["rule"].endswith("free_q") else 0,
                             "tip": f"{condition}, {contrast['meaning']}: {i['mean']:+.5f} [{i['low']:+.5f}, "
                                    f"{i['high']:+.5f}], n = {i['n']}"})
            panels.append({"title": f"{condition}: {title} ({part['complete_episodes']} episodes)", "rows": rows})
    return svgplot.interval_panels(
        panels, title="Whole-episode gains of the selected rules, paired by scenario",
        subtitle=f"J(reference) - J(rule), 95% t intervals; positive favours the rule; band: within ±delta_J = "
                 f"{s2.DELTA_J}",
        x_label="gain in J", band=s2.DELTA_J, legend=[(0, "rules"), (3, "diagnostic")])


def command_tables(args: argparse.Namespace) -> int:
    Path(args.out).write_text(render_tables(read_json(Path(args.results))), encoding="utf-8", newline="\n")
    print(f"tables -> {args.out}")
    return 0


def command_figures(args: argparse.Namespace) -> int:
    results = read_json(Path(args.results))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    order = sorted(results["conditions"], key=lambda x: (x != "slow_cpu", x))
    frozen = {"design": results["design"],
              "conditions": {k: dict(results["conditions"][k]["frozen"],
                                     corrected_redraw=results["conditions"][k]["corrected_redraw"]) for k in order}}
    figures = {"study002_cells.svg": s2.cells_figure(frozen),
               "study002_legal_strata.svg": legal_cells_figure(results),
               "study002_full_history.svg": s2.full_history_figure(frozen, "corrected_redraw"),
               "study002_policies.svg": policies_figure(results)}
    for name, text in figures.items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"figures -> {out}")
    return 0


# --- command line ----------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    tune = commands.add_parser("tune", help="tune the routing-contract families on the calibration episodes")
    tune.add_argument("--conditions", nargs="+", default=list(s2.CONDITIONS))
    tune.add_argument("--out", default=str(TUNING_PATH))
    tune.add_argument("--workers", type=int, default=8)
    tune.set_defaults(run=command_tune)
    freeze = commands.add_parser("freeze", help="write the revision protocol")
    freeze.add_argument("--tuning", default=str(TUNING_PATH))
    freeze.add_argument("--memory-limit-mb", type=int, default=4096)
    freeze.add_argument("--allow-uncommitted", action="store_true")
    freeze.add_argument("--workers", type=int, default=8)
    freeze.set_defaults(run=command_freeze)
    heldout = commands.add_parser("heldout", help="run the corrected redraw and the routing-contract families")
    heldout.add_argument("--conditions", nargs="+", default=list(s2.CONDITIONS))
    heldout.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    heldout.add_argument("--allow-uncommitted", action="store_true")
    heldout.add_argument("--out", default=str(HELDOUT_DIR))
    heldout.add_argument("--workers", type=int, default=8)
    heldout.set_defaults(run=command_heldout)
    analyze = commands.add_parser("analyze", help="recompute every revision estimate from the committed records")
    analyze.add_argument("--protocol", default=str(PROTOCOL_PATH))
    analyze.add_argument("--audit", default=str(REVISION_DIR / "audit"))
    analyze.add_argument("--out", default=str(RESULTS_PATH))
    analyze.set_defaults(run=command_analyze)
    tables = commands.add_parser("tables", help="render the revision tables")
    tables.add_argument("--results", default=str(RESULTS_PATH))
    tables.add_argument("--out", default=str(REVISION_DIR / "tables.md"))
    tables.set_defaults(run=command_tables)
    figures = commands.add_parser("figures", help="render the report figures")
    figures.add_argument("--results", default=str(RESULTS_PATH))
    figures.add_argument("--out", default=str(Path("docs") / "reports" / "figures"))
    figures.set_defaults(run=command_figures)
    dry = commands.add_parser("dry-run", help="rehearse the revision stages, analysis, tables and figures")
    dry.add_argument("--decisions", type=int, default=2)
    dry.add_argument("--first", type=int, default=2000)
    dry.add_argument("--episodes", type=int, default=4)
    dry.add_argument("--out", default=str(s2.RUNS_DIR / "revision-dryrun"))
    dry.add_argument("--workers", type=int, default=8)
    dry.set_defaults(run=command_dry_run)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
