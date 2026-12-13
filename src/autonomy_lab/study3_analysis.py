"""STUDY-003 rehearsal, analysis, tables, figures and replays, for the original round and decision 0006's
supplementary round. Nothing here can change a run: the run digest leaves this module out.

Every file an analysis reads is checked against the protocol it analyses. The held-out records must be exactly
the planned (arm, episode) runs of that protocol, run digest, namespace, method and configuration; the plan, the
selection and the opportunity statistics behind the hypotheses' antecedents must have the SHA-256 the protocol
froze; tables and figures read the sensing summary recomputed from the frozen measurement (the committed summary
must equal it, and the frozen selection must be what the plan's rule gives), results only of the protocol they
name and traces only of the protocol and profile they name. Any mismatch stops the command with status 2 and no
output.

The original protocol's H3 wording ("progressive silent arm") fits two arms. Its reanalysis reports the
antecedent under both readings, always_progressive and progressive-silent, and calls it ambiguous when they
disagree. The supplementary protocol names its reference arm. Both report the actual use of progressive frames
by progressive-silent and progressive-quantized, with an undefined in-time share when nothing was sent.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

from . import ladder_profile as lp
from . import stats, svgplot
from . import study3 as s3
from . import study3_revision as rev
from .enumeration import Action
from .fleet import make_scenario, run_episode
from .numeric import ordered_sum
from .study import digest, read_json, sha256_file, write_json

FROZEN_RESULTS_PATH = s3.STUDY_DIR / "results.json"
ORIGINAL_REANALYSIS_PATH = rev.REVISION_DIR / "original.json"
RESULTS_PATH = rev.REVISION_DIR / "results.json"
TABLES_PATH = rev.REVISION_DIR / "tables.md"
TRACE_PATH = rev.REVISION_DIR / "trace.json"
ANCHOR_CHECK_PATH = s3.STUDY_DIR / "anchor" / "study001_check.json"
FIGURES_DIR = Path("docs") / "reports" / "figures"
OUTCOME_FIELDS = ("cost", "group_costs", "metrics", "counts", "ledger", "diagnostics")


class IntegrityError(ValueError):
    """An input is not exactly what the protocol froze or planned; nothing is published from it."""


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# --- inputs, checked against the protocol --------------------------------------------------------------------

# The original protocol names its inputs by digest only; their paths are the study's.
ORIGINAL_ROLES = {"plan": "PLAN_PATH", "measurement": "MEASUREMENT_PATH", "selection": "SELECTION_PATH",
                  "profile": "PROFILE_PATH", "anchor_profile": "ANCHOR_PROFILE_PATH", "opportunity": "OPPORTUNITY_PATH",
                  "rank": "RANK_PATH", "tuning": "TUNING_PATH", "pilot": "PILOT_PATH"}


def input_files(protocol: dict) -> dict:
    """role -> (path, frozen SHA-256) of every input the protocol names."""
    if "input_files" in protocol:
        return {role: (Path(entry["path"]), entry["sha256"]) for role, entry in protocol["input_files"].items()}
    inputs = protocol.get("inputs", {})
    return {role: (Path(getattr(s3, attribute)), inputs[f"{role}_sha256"])
            for role, attribute in ORIGINAL_ROLES.items() if f"{role}_sha256" in inputs}


def verified(protocol: dict, *roles: str) -> dict:
    """The paths of ``roles``, after checking each file's SHA-256 against the protocol."""
    files, out = input_files(protocol), {}
    for role in roles:
        if role not in files:
            raise IntegrityError(f"the protocol names no {role} file")
        path, wanted = files[role]
        if not path.exists():
            raise IntegrityError(f"{path} ({role}) is missing")
        if sha256_file(path) != wanted:
            raise IntegrityError(f"{path} ({role}) is not the file the protocol froze")
        out[role] = path
    return out


def sensing(protocol: dict) -> tuple[dict, dict]:
    """The sensing summary recomputed from the frozen measurement, and the frozen selection, which must be what the
    plan's rule selects from that summary; the committed summary file must equal the recomputation."""
    paths = verified(protocol, "plan", "measurement", "selection")
    measurement, plan = lp.read_gz(paths["measurement"]), read_json(paths["plan"])
    if measurement.get("plan") != plan:
        raise IntegrityError("the frozen measurement ran another plan")
    summary = json.loads(json.dumps(lp.summarize(measurement)))
    selection = read_json(paths["selection"])
    again = lp.select(summary, plan)
    for key in ("status", "working_point", "feasible", "front", "tied"):
        if again[key] != selection[key]:
            raise IntegrityError(f"the frozen selection's {key} is not what the plan's rule gives")
    if s3.SUMMARY_PATH.exists():
        stored = {k: v for k, v in read_json(s3.SUMMARY_PATH).items() if k not in ("measurement_sha256", "environment")}
        if stored != summary:
            raise IntegrityError("the committed sensing summary is not the summary of the frozen measurement")
    return summary, selection


def same_protocol(document: dict, protocol_path: Path, what: str) -> None:
    if document.get("protocol_sha256") != sha256_file(protocol_path):
        raise IntegrityError(f"the {what} belongs to another protocol than {protocol_path}")


# --- held-out records ----------------------------------------------------------------------------------------


def load_records(protocol: dict, protocol_sha256: str, directory: Path) -> dict:
    """arm -> episode -> record, after checking every file against the frozen plan."""
    directory = Path(directory)
    held = protocol["heldout"]
    first, last = held["episodes"]
    planned = set(range(first, last))
    config_sha = digest(protocol["main_condition"]["config"])
    manifest = read_json(directory / "manifest.json")
    if manifest.get("protocol_sha256") != protocol_sha256:
        raise IntegrityError(f"the manifest names protocol {manifest.get('protocol_sha256')}, not {protocol_sha256}")
    if manifest.get("run_sha256") != protocol["inputs"]["run_sha256"]:
        raise IntegrityError("the held-out runs used other code than the protocol froze")
    problems, out = [], {}
    if sorted(manifest.get("arms", {})) != sorted(protocol["arm_order"]):
        problems.append(f"the manifest lists arms {sorted(manifest.get('arms', {}))}")
    for arm in protocol["arm_order"]:
        path = directory / f"{arm}.json.gz"
        if not path.exists():
            problems.append(f"{arm}: no record file")
            continue
        if manifest.get("arms", {}).get(arm, {}).get("file_sha256") != sha256_file(path):
            problems.append(f"{arm}: the record file differs from the one the manifest names")
        document = lp.read_gz(path)
        for field, wanted in (("protocol_sha256", protocol_sha256), ("run_sha256", protocol["inputs"]["run_sha256"]),
                              ("arm", arm), ("namespace", held["namespace"]),
                              ("condition", protocol["main_condition"]["name"]), ("run_id", manifest.get("run_id"))):
            if document.get(field) != wanted:
                problems.append(f"{arm}: {field} is {document.get(field)!r}, planned {wanted!r}")
        method_sha = digest(protocol["arms"][arm]["method"])
        seen = {}
        for index, record in enumerate(document.get("records", [])):
            episode = record.get("episode")
            if episode not in planned:
                problems.append(f"{arm}: record {index} has unplanned episode {episode!r}")
                continue
            if episode in seen:
                problems.append(f"{arm}: episode {episode} appears twice")
                continue
            seen[episode] = record
            if record.get("method_sha256") != method_sha or record.get("config_sha256") != config_sha:
                problems.append(f"{arm}: episode {episode} ran another method or configuration")
            if record.get("status") == "ok":
                if not _finite(record.get("cost")):
                    problems.append(f"{arm}: episode {episode} succeeded without a finite J")
            elif record.get("status") != "failed":
                problems.append(f"{arm}: episode {episode} has status {record.get('status')!r}")
        missing = sorted(planned - set(seen))
        if missing:
            problems.append(f"{arm}: {len(missing)} planned episodes are missing, first {missing[:3]}")
        out[arm] = seen
    if problems:
        more = f"; and {len(problems) - 8} more" if len(problems) > 8 else ""
        raise IntegrityError("; ".join(problems[:8]) + more)
    return out


def same_outcome(a: dict, b: dict) -> bool:
    """Equal in every outcome field; the diagnostics' count of decisions by delivered symbol may differ."""
    if any(a.get(field) != b.get(field) for field in ("status", "cost", "group_costs", "metrics", "counts", "ledger")):
        return False
    da, db = a.get("diagnostics") or {}, b.get("diagnostics") or {}
    return all(da.get(k) == db.get(k) for k in set(da) | set(db) if k != "by_symbol")


# --- verdicts ----------------------------------------------------------------------------------------------------


def labels(interval: dict, delta: float) -> list[str]:
    """Equivalent: inside (-delta, delta). Insufficient precision: contains 0 and reaches beyond +-delta."""
    out = []
    if -delta < interval["low"] and interval["high"] < delta:
        out.append("equivalent")
    if interval["low"] <= 0 <= interval["high"] and (interval["low"] <= -delta or interval["high"] >= delta):
        out.append("insufficient precision")
    return out


def h2_verdict(interval: dict, delta: float) -> str:
    if interval["low"] > delta:
        return "meaningful net gain"
    if interval["high"] < delta:
        return "net gain of delta_J not supported" + ("; net loss" if interval["high"] < 0 else "")
    return "undecided"


def h3_sign(interval: dict) -> str:
    if interval["low"] > 0:
        return "positive"
    if interval["high"] < 0:
        return "negative"
    return "undecided"


def h3_size(interval: dict, delta: float) -> str:
    if interval["low"] > delta:
        return "meaningful, positive"
    if interval["high"] < -delta:
        return "meaningful, negative"
    if -delta < interval["low"] and interval["high"] < delta:
        return "practically equivalent to zero"
    return "size not established"


# --- mechanism -----------------------------------------------------------------------------------------------


def _sum_tables(records: list[dict], field: str) -> dict:
    total: dict = {}
    for record in records:
        for key, value in record["diagnostics"][field].items():
            if isinstance(value, list):
                existing = total.setdefault(key, [0] * len(value))
                total[key] = [a + b for a, b in zip(existing, value)]
            else:
                total[key] = total.get(key, 0) + value
    return dict(sorted(total.items()))


LEDGER_KEYS = ("data", "sensing_data", "feedback", "request", "grant", "ack", "idle")
METRIC_KEYS = ("rms_position_mm", "rms_speed_mm_s", "rms_control_mm_s2", "mean_age_us", "worst_group_cost",
               "group_failures")
COUNT_KEYS = ("missed_ticks", "skipped_cpu", "superseded", "refine_replaced", "refine_dropped", "held_sends",
              "transactions", "measurements_fused", "measurements_duplicate", "measurements_late", "measurements_gated")
ACTIONS = ("precise", "fast", "progressive")


def mechanism(records: list[dict]) -> dict:
    """One arm over complete episodes: actions in the charged window and over the whole episode (the warm-up
    included), results ready, failed and sent, progressive outcomes, the waits from a frame's first result to its
    data frame, processor time in the charged window and as service of the charged frames, and ledgers."""
    n = len(records)
    counts = _sum_tables(records, "counts")
    cpu = _sum_tables(records, "cpu")
    frames = {k.split("|", 1)[1]: v for k, v in counts.items() if k.startswith("frames|")}
    decided = sum(v for k, v in frames.items() if k != "skipped")
    sent = {k.split("|", 1)[1]: v for k, v in counts.items() if k.startswith("sent|")}
    outcomes = {k.split("|", 1)[1]: v for k, v in counts.items() if k.startswith("progressive|")}
    refined = outcomes.get("refined_sent", 0)
    coarse = outcomes.get("coarse_sent_refine_later", 0) + outcomes.get("coarse_sent_no_refine", 0)
    refine_jobs = frames.get("progressive", 0) - outcomes.get("coarse_failed", 0)
    precise_frames = frames.get("precise", 0)
    changed = sum(v for k, v in counts.items() if k.startswith("message_changed|"))
    episode_actions = {a: sum(r["counts"].get(a, 0) for r in records) for a in ACTIONS}
    scoring = lambda r, a: r["diagnostics"]["counts"].get(f"frames|{a}", 0)
    mean = lambda values: ordered_sum(list(values)) / n
    return {
        "episodes": n, "frames": frames, "decided": decided,
        "action_share": {k: v / decided for k, v in frames.items() if k != "skipped"} if decided else {},
        "episode_actions": episode_actions,
        "warmup_actions": {a: episode_actions[a] - frames.get(a, 0) for a in ACTIONS},
        "episodes_choosing": {a: sum(scoring(r, a) > 0 for r in records) for a in ACTIONS},
        "episodes_warmup_only": {a: sum(r["counts"].get(a, 0) > 0 and scoring(r, a) == 0 for r in records)
                                 for a in ACTIONS},
        "ready": {k.split("|", 1)[1]: v for k, v in counts.items() if k.startswith("ready|")},
        "failed": {k.split("|", 1)[1]: v for k, v in counts.items() if k.startswith("failed|")},
        "sent": sent, "progressive_outcomes": outcomes,
        "refined_sent": refined, "coarse_sent": coarse,
        "in_time_share": refined / (refined + coarse) if refined + coarse else None,
        "message_changed": changed, "message_changed_share": changed / decided if decided else 0.0,
        "by_symbol": _sum_tables(records, "by_symbol"), "by_delay": _sum_tables(records, "by_delay"),
        "waits_us": _sum_tables(records, "waits_us"), "first_job_delay_us": _sum_tables(records, "first_job_delay_us"),
        "cpu_us_per_episode": {k: v / n for k, v in cpu.items()},
        "cpu_frame_service_us_per_episode": ordered_sum([v for k, v in cpu.items() if k.startswith("busy_us|")]) / n,
        "cpu_window_busy_us_per_episode": mean(ordered_sum(r["ledger"]["cpu_busy"]) for r in records),
        "refine_mean_service_us": cpu.get("busy_us|progressive|refine", 0) / refine_jobs if refine_jobs > 0 else None,
        "precise_mean_service_us": cpu.get("busy_us|precise|precise", 0) / precise_frames if precise_frames else None,
        "ledger_us_per_episode": {k: mean(r["ledger"][k] for r in records) for k in LEDGER_KEYS},
        "metrics": {k: mean(r["metrics"][k] for r in records) for k in METRIC_KEYS
                    if all(r["metrics"].get(k) is not None for r in records)},
        "counts_per_episode": {k: mean(r["counts"].get(k, 0) for r in records) for k in COUNT_KEYS},
        "wait_edges_us": records[0]["diagnostics"]["wait_edges_us"] if records else [],
        "delay_cuts_us": records[0]["diagnostics"]["delay_cuts_us"] if records else [],
    }


def use_of(m: dict) -> dict:
    """What a rule actually did with the progressive action; the in-time share is undefined without a send."""
    sends = m["refined_sent"] + m["coarse_sent"]
    return {"choices": m["frames"].get("progressive", 0), "warmup_choices": m["warmup_actions"]["progressive"],
            "episodes_choosing": m["episodes_choosing"]["progressive"],
            "episodes_warmup_only": m["episodes_warmup_only"]["progressive"],
            "sends": sends, "refined_sent": m["refined_sent"], "coarse_sent": m["coarse_sent"],
            "in_time_share": m["refined_sent"] / sends if sends else None}


def environment(arms: dict, opportunity: dict, selection: dict, condition: str, band: list, arm: str) -> dict:
    """H3's antecedent read on one arm: the perception selection found a feasible point, the opportunity
    statistics covered this condition with low increment, and the arm re-measures on held-out frames both the low
    increment (its mean refinement service at most a third of always_precise's mean precise service) and the
    overlap (its in-time share in the band). Any missing measurement leaves the antecedent uncovered."""
    reference = arms[arm]["mechanism"]
    refine = reference["refine_mean_service_us"]
    precise = arms["always_precise"]["mechanism"]["precise_mean_service_us"] if "always_precise" in arms else None
    share = reference["in_time_share"]
    checks = {"perception_feasible": selection.get("status") == "selected",
              "preselected": (opportunity["outcome"]["status"] == "covered" and opportunity["outcome"]["main"] == condition),
              "low_increment_perception": bool(opportunity.get("low_increment")),
              "low_increment_heldout": refine is not None and precise is not None and refine <= precise / 3,
              "overlap_heldout": share is not None and band[0] <= share <= band[1]}
    return {"arm": arm, "opportunity_in_time_share": opportunity["conditions"][condition]["in_time_share"],
            "heldout_in_time_share": share, "in_time_band": band, "heldout_refine_mean_us": refine,
            "heldout_precise_mean_us": precise, **checks, "covered": all(checks.values())}


def interaction_structure(by_arm: dict, complete: list, values: dict) -> dict:
    """Where I comes from: whether the quantized arms coincide, so that I is the silent arms' difference, how many
    episodes have I != 0, and in how many the progressive silent rule took the progressive action in the charged
    window or only in the warm-up."""
    q_equal = sum(by_arm["exclusive-quantized"][e]["cost"] == by_arm["progressive-quantized"][e]["cost"] for e in complete)
    silent = [by_arm["exclusive-silent"][e]["cost"] - by_arm["progressive-silent"][e]["cost"] for e in complete]
    rule = by_arm["progressive-silent"]
    charged = [e for e in complete if rule[e]["diagnostics"]["counts"].get("frames|progressive", 0) > 0]
    warmup = [e for e in complete if rule[e]["counts"].get("progressive", 0) > 0 and e not in charged]
    largest = max(range(len(complete)), key=lambda i: abs(values["I"][i]))
    return {"episodes": len(complete), "quantized_arms_equal": q_equal,
            "I_equals_silent_difference": q_equal == len(complete)
            and all(abs(i - s) <= 1e-12 for i, s in zip(values["I"], silent)),
            "nonzero_I": sum(v != 0 for v in values["I"]),
            "progressive_silent_charged_episodes": len(charged), "progressive_silent_warmup_only_episodes": warmup,
            "largest_I": {"episode": complete[largest], "I": values["I"][largest]}}


# --- the analysis ------------------------------------------------------------------------------------------------


def analyze(protocol: dict, protocol_sha256: str, directory) -> dict:
    by_arm = load_records(protocol, protocol_sha256, Path(directory))
    # Review the complete frozen package, including calibration inputs not read by the estimators.
    frozen = input_files(protocol)
    paths = verified(protocol, *sorted(frozen.keys() | {"plan", "selection", "opportunity"}))
    plan, selection, opportunity = (read_json(paths[role]) for role in ("plan", "selection", "opportunity"))
    condition = protocol["main_condition"]["name"]
    if condition not in opportunity["conditions"]:
        raise IntegrityError(f"the opportunity statistics have no condition {condition}")
    first, last = protocol["heldout"]["episodes"]
    planned = list(range(first, last))
    complete = [e for e in planned if all(by_arm[arm][e]["status"] == "ok" for arm in protocol["arm_order"])]
    if len(complete) < 2:
        raise IntegrityError("fewer than two complete episodes: no paired interval can be formed")
    delta, level = protocol["metric"]["delta_J"], protocol["metric"]["level"]
    costs = {arm: {e: by_arm[arm][e]["cost"] for e in complete} for arm in protocol["arm_order"]}
    definitions = protocol["contrasts"]["primary"] + protocol["contrasts"]["secondary"]
    values = rev.contrast_series(definitions, costs, complete)
    primary = {name for name, _, _ in protocol["contrasts"]["primary"]}
    contrasts = {}
    for name, first_arm, second_arm in definitions:
        series = values[name]
        entry = {"role": "primary" if name in primary else "secondary", "definition": [first_arm, second_arm],
                 "nominal": stats.mean_interval(series, 0.95).as_dict()}
        if name in primary:
            entry["adjusted"] = stats.mean_interval(series, level).as_dict()
            entry["labels"] = labels(entry["adjusted"], delta)
        contrasts[name] = entry
    if "decompositions" in protocol:
        residual = {r: max(abs(ordered_sum([values[t][i] for t in spec["terms"]]) - values[spec["total"]][i])
                           for i in range(len(complete))) for r, spec in protocol["decompositions"].items()}
    else:
        residual = {r: max(abs(values[f"content_{r}"][i] + values[f"occupancy_{r}"][i] - values[f"V_{r}"][i])
                           for i in range(len(complete))) for r in ("exclusive", "progressive")}
    identities = []
    for spec in protocol.get("identities", []):
        a, b = spec["arms"]
        differing = [e for e in complete if not same_outcome(by_arm[a][e], by_arm[b][e])]
        identities.append({**spec, "episodes": len(complete), "identical": len(complete) - len(differing),
                           "first_differing": differing[:5], "holds": (not spec["applies"]) or not differing})
    arms = {}
    for arm in protocol["arm_order"]:
        records = [by_arm[arm][e] for e in complete]
        arms[arm] = {"cost": stats.mean_interval([r["cost"] for r in records], 0.95).as_dict(),
                     "failed": sum(by_arm[arm][e]["status"] != "ok" for e in planned),
                     "mechanism": mechanism(records), "method": protocol["arms"][arm]["method"],
                     "profile": protocol["arms"][arm]["profile"]}
    band = plan["opportunity"]["in_time_band"]
    reference = protocol.get("h3_reference_arm")
    reading_arms = [reference] if reference else ["always_progressive", "progressive-silent"]
    readings = {arm: environment(arms, opportunity, selection, condition, band, arm) for arm in reading_arms}
    covered = [readings[arm]["covered"] for arm in reading_arms]
    antecedent = "covered" if all(covered) else ("condition not covered" if not any(covered) else "ambiguous")
    main_stats = opportunity["conditions"][condition]
    i_interval = contrasts["I"]["adjusted"]
    hypotheses = {
        "H2": {"primary": "V_exclusive", "second": "V_progressive",
               "V_exclusive": h2_verdict(contrasts["V_exclusive"]["adjusted"], delta),
               "V_progressive": h2_verdict(contrasts["V_progressive"]["adjusted"], delta),
               "ratio": main_stats["h2_ratio"],
               "antecedent": "covered" if main_stats["h2_same_order"] else "condition not covered"},
        "H3": {"sign": h3_sign(i_interval), "size": h3_size(i_interval, delta), "antecedent": antecedent,
               "reading_arms": reading_arms, "positive_evidence": h3_sign(i_interval) == "positive" and antecedent == "covered"},
    }
    use = {arm: use_of(arms[arm]["mechanism"]) for arm in protocol.get("use_arms", rev.USE_ARMS)}
    episode = complete[0]
    cells = ("exclusive-silent", "exclusive-quantized", "progressive-silent", "progressive-quantized")
    raw = {cell: costs[cell][episode] for cell in cells}
    v_ex = raw["exclusive-silent"] - raw["exclusive-quantized"]
    v_pr = raw["progressive-silent"] - raw["progressive-quantized"]
    reconstruction = {"episode": episode, "costs": raw, "V_exclusive": v_ex, "V_progressive": v_pr, "I": v_ex - v_pr,
                      "matches": {"V_exclusive": v_ex == values["V_exclusive"][0],
                                  "V_progressive": v_pr == values["V_progressive"][0],
                                  "I": v_ex - v_pr == values["I"][0]}}
    return {
        "study": "STUDY-003", "part": protocol.get("part", "original"), "protocol_sha256": protocol_sha256,
        "run_sha256": protocol["inputs"]["run_sha256"],
        "inputs_verified": {role: checksum for role, (_, checksum) in frozen.items()},
        "main_condition": {k: protocol["main_condition"][k] for k in ("name", "spec", "thresholds_us", "status")},
        "working_point": protocol["working_point"],
        "episodes": {"planned": len(planned), "complete": len(complete),
                     "incomplete": [e for e in planned if e not in complete]},
        "delta_J": delta, "level": level, "contrasts": contrasts, "decomposition_residual": residual,
        "identities": identities, "arm_order": list(protocol["arm_order"]), "arms": arms,
        "antecedent_readings": readings, "hypotheses": hypotheses,
        "use": use, "interaction": interaction_structure(by_arm, complete, values), "reconstruction": reconstruction,
    }


def frozen_era_comparison(results: dict, frozen: dict) -> dict:
    """The original round's numbers against the results the frozen-era code wrote: every contrast interval and
    every arm's cost interval must be equal; the antecedent reading is the corrected part."""
    differences, compared = [], 0
    for name, entry in frozen["contrasts"].items():
        for kind in ("nominal", "adjusted"):
            if kind in entry:
                compared += 1
                if results["contrasts"].get(name, {}).get(kind) != entry[kind]:
                    differences.append(f"{name}/{kind}")
    for arm, entry in frozen["arms"].items():
        compared += 1
        if results["arms"].get(arm, {}).get("cost") != entry["cost"]:
            differences.append(f"{arm}/cost")
    return {"compared": compared, "identical": not differences, "differences": differences,
            "frozen_H3_antecedent": frozen["hypotheses"]["H3"]["antecedent"],
            "corrected_H3_antecedent": results["hypotheses"]["H3"]["antecedent"]}


def command_analyze(args: argparse.Namespace) -> int:
    if args.original:
        args.protocol, args.heldout = str(s3.PROTOCOL_PATH), str(s3.HELDOUT_DIR)
        args.compare_frozen = str(FROZEN_RESULTS_PATH)
    output = Path(args.out) if args.out is not None else (ORIGINAL_REANALYSIS_PATH if args.original else RESULTS_PATH)
    protocol_path = Path(args.protocol)
    try:
        protocol = read_json(protocol_path)
        results = analyze(protocol, sha256_file(protocol_path), Path(args.heldout))
        if args.compare_frozen:
            frozen = read_json(Path(args.compare_frozen))
            same_protocol(frozen, protocol_path, "frozen-era results")
            results["frozen_era"] = frozen_era_comparison(results, frozen)
    except (IntegrityError, KeyError, TypeError, FileNotFoundError) as error:
        print(f"analysis stopped: {type(error).__name__}: {error}")
        return 2
    write_json(output, results)
    h = results["hypotheses"]
    print(f"{results['episodes']['complete']} complete episodes; I {results['contrasts']['I']['adjusted']['mean']:+.6f} "
          f"({h['H3']['sign']}, {h['H3']['size']}, antecedent {h['H3']['antecedent']}); H2 {h['H2']['V_exclusive']} "
          f"-> {output}")
    return 0


# --- tables ------------------------------------------------------------------------------------------------

ARM_ZH = {"exclusive-silent": "互斥·静默", "exclusive-null": "互斥·空广播", "exclusive-quantized": "互斥·量化",
          "exclusive-free": "互斥·免费（诊断）", "exclusive-constant": "互斥·常量符号 M",
          "progressive-silent": "渐进·静默", "progressive-null": "渐进·空广播", "progressive-quantized": "渐进·量化",
          "progressive-free": "渐进·免费（诊断）", "progressive-constant": "渐进·常量符号 M",
          "always_precise": "参照：始终精（互斥·静默）", "always_progressive": "参照：始终渐进（渐进·静默）",
          "anchor_precise": "参照：STUDY-001 轮廓始终精"}
CONTRAST_ZH = {
    "V_exclusive": "V（互斥）= J(静默) − J(量化)", "V_progressive": "V（渐进）= J(静默) − J(量化)",
    "I": "交互差 I = V（互斥） − V（渐进）",
    "content_exclusive": "内容（互斥）= J(空广播) − J(量化)", "occupancy_exclusive": "占用与选策响应（互斥）= J(静默) − J(空广播)",
    "content_progressive": "内容（渐进）= J(空广播) − J(量化)", "occupancy_progressive": "占用与选策响应（渐进）= J(静默) − J(空广播)",
    "free_value_exclusive": "免费符号（互斥，诊断）= J(静默) − J(免费)", "free_value_progressive": "免费符号（渐进，诊断）= J(静默) − J(免费)",
    "refinement_silent": "精化效应（静默）= J(互斥) − J(渐进)", "refinement_quantized": "精化效应（量化）= J(互斥) − J(渐进)",
    "silent_rule_vs_always_precise": "静默规则对始终精 = J(始终精) − J(互斥·静默)",
    "progressive_rule_vs_always_progressive": "渐进静默规则对始终渐进 = J(始终渐进) − J(渐进·静默)",
    "anchor_vs_working_point": "旧轮廓对工作点（均始终精）= J(STUDY-001 轮廓) − J(工作点)",
    "occupancy_response_exclusive": "占用与选策响应（互斥）S − N", "occupancy_response_progressive": "占用与选策响应（渐进）S − N",
    "rule_under_constant_exclusive": "常量输入下两条规则（互斥）N − M", "rule_under_constant_progressive": "常量输入下两条规则（渐进）N − M",
    "content_fixed_rule_exclusive": "固定量化规则的内容（互斥）M − Q", "content_fixed_rule_progressive": "固定量化规则的内容（渐进）M − Q",
    "content_independent_exclusive": "等占用、独立选策（互斥）N − Q", "content_independent_progressive": "等占用、独立选策（渐进）N − Q",
}
VERDICT_ZH = {"meaningful net gain": "有意义净收益", "net gain of delta_J not supported": "不支持 δ_J 量级的净收益",
              "net gain of delta_J not supported; net loss": "不支持 δ_J 量级的净收益；净损失", "undecided": "未决",
              "positive": "为正", "negative": "为负", "meaningful, positive": "有意义的正值",
              "meaningful, negative": "有意义的负值", "practically equivalent to zero": "实际等价于零",
              "size not established": "量级未定", "covered": "满足", "condition not covered": "条件未覆盖",
              "ambiguous": "两种读法相反，不能宣布覆盖", "equivalent": "等效", "insufficient precision": "检验能力不足"}
ACTION_ZH = {"precise": "精", "fast": "快", "progressive": "渐进", "skipped": "跳帧"}
KIND_ZH = {"anchor": "固定锚点", "table": "查表", "shared_history": "共享纯历史查表", "own_history": "本格纯历史查表",
           "own_symbol": "本格历史×符号查表"}


def _num(value, digits=5, signed=False) -> str:
    if value is None:
        return "未定义"
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return text.replace("-", "−")


def _interval(entry: dict, digits=5) -> str:
    return f"{_num(entry['mean'], digits, True)} [{_num(entry['low'], digits, True)}, {_num(entry['high'], digits, True)}]"


def _yes(value) -> str:
    return "是" if value else "否"


def _describe(entry: dict) -> str:
    if entry["kind"] == "anchor":
        return f"始终{ACTION_ZH[entry['action']]}"
    switched = "、".join(f"{ACTION_ZH[a]}×{sum(1 for _, x in entry['actions'] if x == a)}"
                         for a in sorted({x for _, x in entry["actions"]}))
    where = {"table": "", "shared_history": f"（{entry.get('source')} 排序 k={entry.get('k')}）",
             "own_history": f"（{entry.get('source')} 排序 k={entry.get('k')}）",
             "own_symbol": f"（{entry.get('source')} 排序 k={entry.get('k')}）"}[entry["kind"]]
    return f"{KIND_ZH[entry['kind']]}{where}：基于始终{ACTION_ZH[entry['base']]}，{len(entry['actions'])} 个键改为{switched}"


def sensing_lines(summary: dict, selection: dict, opportunity: dict) -> list[str]:
    wp = selection["working_point"]
    lines = ["## 1　感知：工作点、锚点与直接精路径", "",
             "由冻结的测量重新汇总，按预登记权重（六个非暗模糊档位）。失败含传输后误差超过 8 mm 的结果；RMS 与偏差只计非粗差结果。", "",
             "| 路径 | 失败份额 | 算法 RMS mm | 传输后 RMS mm | 偏差 mm | 耗时 p50 / p90 / p99 µs | 报文字节 |",
             "| --- | ---: | ---: | ---: | ---: | --- | ---: |"]

    def row(name, entry, size):
        w = entry["weighted"]
        times = w["time_us"]
        lines.append(f"| {name} | {w['failure_share']:.1%} | {_num(w['algorithm_rms_mm'], 4)} | {_num(w['sent_rms_mm'], 4)} | "
                     f"{_num(w['sent_mean_mm'], 4, True)} | {times['p50']:.0f} / {times['p90']:.0f} / {times['p99']:.0f} | {size} |")

    candidate = summary["candidates"][wp]
    row(f"工作点 {wp} 粗级", candidate["coarse"], 13)
    row(f"工作点 {wp} 精化增量", candidate["refine"], 13)
    row("直接精路径（1/256 mm 报文）", summary["precise"], 13)
    row("直接精路径（STUDY-001 报文 1/16 mm）", summary["precise_legacy_codec"], 13)
    row("锚点快路径（STUDY-001 报文 2 mm）", summary["legacy"]["coarse"], 11)
    row("锚点快路径（若用 1/256 mm 报文）", summary["legacy"]["coarse_uniform_codec"], 13)
    row("锚点精化增量", summary["legacy"]["refine"], 13)
    chain = candidate["chain_us"]
    lines += ["", f"工作点链路（粗级加精化）耗时 p50 / p90 / p99 = {chain['p50']:.0f} / {chain['p90']:.0f} / {chain['p99']:.0f} µs。"
              f"可行候选 {len(selection['feasible'])} 个，前沿 {len(selection['front'])} 个（{', '.join(selection['front'])}），"
              f"并列 {', '.join(selection['tied'])}。", "",
              "## 2　机会统计与主工况", "",
              "始终渐进、静默臂，命名空间 study003-opportunity 的校准回合 0～9；不读闭环代价。q 为上信道的渐进帧中以精化结果上信道的份额。", "",
              "| 工况 | q | 等待 p50 / p90 µs | 精化服务 p50 µs | H2 比值 | 同量级 | 重叠 |", "| --- | ---: | --- | ---: | ---: | --- | --- |"]
    outcome = opportunity["outcome"]
    for name, entry in opportunity["conditions"].items():
        mark = "**主工况**" if name == outcome["main"] else ""
        lines.append(f"| {name} {mark} | {entry['in_time_share']:.3f} | {entry['wait_us']['p50']} / {entry['wait_us']['p90']} | "
                     f"{entry['refine_service_us']['p50']} | {entry['h2_ratio']:.2f} | {_yes(entry['h2_same_order'])} | "
                     f"{_yes(name in outcome['overlapping'])} |")
    unit = [e["in_time_share"] for e in opportunity["conditions"].values() if e["cpu_scale"] == 1]
    lines += ["", f"本机速度（×1）下 q 最小为 {min(unit):.5f}，三种负载都高于重叠区间上限。", ""]
    return lines


def tuning_lines(tuning: dict, cells: list[str], number: str) -> list[str]:
    lines = [f"### {number}　候选族与冻结选择", "",
             f"每格 {len(next(iter(tuning['cells'].values()))['candidates'])} 个候选，校准回合 {len(tuning['episodes'])} 个"
             f"（命名空间 {tuning['namespace']}），选平均 J 最低者，并列取编号小者。", "",
             "| 格 | 冻结选择 | 调参平均 J | 始终精的调参平均 J | 族内能力：历史 / 符号 / 渐进就绪 |", "| --- | --- | ---: | ---: | --- |"]
    for cell in cells:
        entry = tuning["cells"][cell]
        chosen = entry["candidates"][entry["selected"]]
        cap = entry["family_capability"]
        lines.append(f"| {ARM_ZH[cell]} | {_describe(chosen)} | {chosen['mean_J']:.6f} | {entry['candidates'][0]['mean_J']:.6f} | "
                     f"{_yes(cap['history'])} / {_yes(cap['symbol'])} / {_yes(cap['readiness'])} |")
    if "rule_counts" in next(iter(tuning["cells"].values())):
        lines += ["", "| 格 | 规则数（按类） | 评分次数 |", "| --- | --- | ---: |"]
        for cell in cells:
            entry = tuning["cells"][cell]
            kinds = "，".join(f"{KIND_ZH[k]} {v}" for k, v in entry["rule_counts"].items())
            lines.append(f"| {ARM_ZH[cell]} | {kinds} | {entry['evaluations']} |")
    lines.append("")
    return lines


def capability_lines(tuning: dict) -> list[str]:
    lines = ["**构造例**　在构造的合法视图上直接调用部署规则：", "",
             "| 格 | 候选 | 历史不同、符号相同 | 历史相同、符号不同 |", "| --- | --- | --- | --- |"]
    for cell, entry in tuning["cells"].items():
        history = next((c for c in entry["candidates"] if c["capability"]["history"]), None)
        symbol = next((c for c in entry["candidates"] if c["capability"]["symbol"]), None)
        h = (f"#{history['index']}：{history['capability']['history_example']['keys'][0]} → "
             f"{history['capability']['history_example']['actions'][0]}，{history['capability']['history_example']['keys'][1]} → "
             f"{history['capability']['history_example']['actions'][1]}") if history else "—"
        s = (f"#{symbol['index']}：{symbol['capability']['symbol_example']['key']}，符号 "
             f"{symbol['capability']['symbol_example']['views'][0]['feedback'][0]} → {symbol['capability']['symbol_example']['actions'][0]}，"
             f"符号 {symbol['capability']['symbol_example']['views'][1]['feedback'][0]} → {symbol['capability']['symbol_example']['actions'][1]}"
             ) if symbol else "—"
        lines.append(f"| {ARM_ZH[cell]} | 共 {len(entry['candidates'])} 个 | {h} | {s} |")
    lines.append("")
    return lines


def _arms(results: dict) -> list[tuple[str, dict]]:
    """Arms in the protocol's order (results files are written with sorted keys)."""
    order = results.get("arm_order") or list(results["arms"])
    return [(arm, results["arms"][arm]) for arm in order]


def round_lines(results: dict, number: str, title: str) -> list[str]:
    level = results["level"]
    episodes = results["episodes"]
    lines = [f"### {number}　{title}：留出闭环代价 J", "",
             f"计划 {episodes['planned']} 个回合，完整 {episodes['complete']} 个。均值与 95% t 区间半宽，越低越好。", "",
             "| 臂 | J | 失败运行 |", "| --- | ---: | ---: |"]
    for arm, entry in _arms(results):
        cost = entry["cost"]
        lines.append(f"| {ARM_ZH[arm]} | {cost['mean']:.6f} ± {(cost['high'] - cost['mean']):.6f} | {entry['failed']} |")
    lines += ["", f"### {number}.1　主比较", "",
              f"回合级配对差，正值有利于减号后的臂。判读用 Bonferroni 调整后的 {level:.2%} 区间，另列 95% 区间。δ_J = {results['delta_J']}。", "",
              f"| 比较 | 均值 [{level:.2%} 区间] | 95% 区间 | 标签 |", "| --- | --- | --- | --- |"]
    for name in ("V_exclusive", "V_progressive", "I"):
        entry = results["contrasts"][name]
        tags = "、".join(VERDICT_ZH[x] for x in entry["labels"]) or "—"
        lines.append(f"| {CONTRAST_ZH[name]} | {_interval(entry['adjusted'], 6)} | {_interval(entry['nominal'], 6)} | {tags} |")
    lines += ["", f"### {number}.2　次要比较（描述性，95% 区间）", "", "| 比较 | 均值 [95% 区间] |", "| --- | --- |"]
    for name, entry in results["contrasts"].items():
        if entry["role"] == "secondary":
            lines.append(f"| {CONTRAST_ZH[name]} | {_interval(entry['nominal'], 6)} |")
    residual = "，".join(f"{r} {v:.1e}" for r, v in results["decomposition_residual"].items())
    lines += ["", f"分解核对，每回合各项之和与 V 之差的最大绝对值：{residual}。"]
    for identity in results.get("identities", []):
        pair = f"{ARM_ZH[identity['arms'][0]]} 与 {ARM_ZH[identity['arms'][1]]}"
        same = f"{identity['identical']}/{identity['episodes']} 个回合的闭环结果一致（不含按符号分组的计数）"
        if identity["applies"]:
            lines.append(f"恒等核对 {pair}：选中的量化规则忽略符号，恒等式适用，{same}，{'成立' if identity['holds'] else '不成立'}。")
        else:
            lines.append(f"恒等核对 {pair}：选中的量化规则读取符号，恒等式不适用；仅作描述，{same}。")
    h, readings = results["hypotheses"], results["antecedent_readings"]
    lines += ["", f"### {number}.3　假设判读", "", "| 假设 | 判读 | 条件前件 |", "| --- | --- | --- |",
              f"| H2 主 V（互斥） | {VERDICT_ZH[h['H2']['V_exclusive']]} | {VERDICT_ZH[h['H2']['antecedent']]}：比值 {h['H2']['ratio']:.3f} |",
              f"| H2 第二 V（渐进） | {VERDICT_ZH[h['H2']['V_progressive']]} | 同上 |",
              f"| H3 符号 | {VERDICT_ZH[h['H3']['sign']]} | {VERDICT_ZH[h['H3']['antecedent']]} |",
              f"| H3 实际意义 | {VERDICT_ZH[h['H3']['size']]} | — |", "",
              "| H3 前件的读法（臂） | 感知可行 | 机会预选覆盖 | 低增量（感知） | 低增量（留出：精化 / 直接精 µs） | 留出 q | 重叠 | 覆盖 |",
              "| --- | --- | --- | --- | --- | ---: | --- | --- |"]
    for arm, r in readings.items():
        lines.append(f"| {ARM_ZH[arm]} | {_yes(r['perception_feasible'])} | {_yes(r['preselected'])} | {_yes(r['low_increment_perception'])} | "
                     f"{_yes(r['low_increment_heldout'])}（{_num(r['heldout_refine_mean_us'], 0)} / {_num(r['heldout_precise_mean_us'], 0)}） | "
                     f"{_num(r['heldout_in_time_share'], 4)} | {_yes(r['overlap_heldout'])} | {_yes(r['covered'])} |")
    lines += ["", f"### {number}.4　冻结规则对渐进动作的实际使用", "",
              "q 的分母为已发送的合格渐进帧，分母为零时未定义；只解释机制，不筛选主比较。", "",
              "| 臂 | 计分期选渐进帧数 | 预热期选渐进帧数 | 计分期选渐进的回合 | 仅预热期选的回合 | 发精化 | 发粗 | q |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, u in results["use"].items():
        lines.append(f"| {ARM_ZH[arm]} | {u['choices']} | {u['warmup_choices']} | {u['episodes_choosing']} | {u['episodes_warmup_only']} | "
                     f"{u['refined_sent']} | {u['coarse_sent']} | {_num(u['in_time_share'], 4)} |")
    i = results["interaction"]
    lines += ["", f"交互差的来源：两个量化臂在 {i['quantized_arms_equal']}/{i['episodes']} 个回合 J 相等；"
              f"I {'逐回合等于两静默臂之差' if i['I_equals_silent_difference'] else '不总等于两静默臂之差'}；"
              f"{i['nonzero_I']} 个回合 I ≠ 0；渐进·静默规则在 {i['progressive_silent_charged_episodes']} 个回合的计分期选过渐进，"
              f"另 {len(i['progressive_silent_warmup_only_episodes'])} 个回合只在预热期选过（{', '.join(map(str, i['progressive_silent_warmup_only_episodes'])) or '无'}）；"
              f"|I| 最大的是回合 {i['largest_I']['episode']}，I = {_num(i['largest_I']['I'], 8, True)}。", "",
              f"### {number}.5　机制与资源账（完整回合）", "",
              "| 臂 | 计分期动作 精 / 快 / 渐进 | 预热期动作 精 / 快 / 渐进 | 上信道 精 / 精化 / 粗 / 未发 | 就绪 粗 / 精化 / 精 | 声明失败 | 符号改变决定 | 下线精化 CPU µs/回合 | 计分窗 CPU 占用 µs/回合 | 计分帧服务 µs/回合 | 反馈空口 µs/回合 | 漏拍/回合 |",
              "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, entry in _arms(results):
        m = entry["mechanism"]
        sent = {}
        for key, value in m["sent"].items():
            path = key.split("|")[1]
            sent[path] = sent.get(path, 0) + value
        ready = {}
        for key, value in m["ready"].items():
            path = key.split("|")[1]
            ready[path] = ready.get(path, 0) + value
        frames, warm = m["frames"], m["warmup_actions"]
        lines.append(
            f"| {ARM_ZH[arm]} | {frames.get('precise', 0)} / {frames.get('fast', 0)} / {frames.get('progressive', 0)} | "
            f"{warm['precise']} / {warm['fast']} / {warm['progressive']} | "
            f"{sent.get('precise', 0)} / {sent.get('refine', 0)} / {sent.get('fast', 0)} / {sent.get('none', 0)} | "
            f"{ready.get('fast', 0)} / {ready.get('refine', 0)} / {ready.get('precise', 0)} | {sum(m['failed'].values())} | "
            f"{m['message_changed']} | {m['cpu_us_per_episode'].get('refine_off_air_us', 0):.0f} | "
            f"{m['cpu_window_busy_us_per_episode']:.0f} | {m['cpu_frame_service_us_per_episode']:.0f} | "
            f"{m['ledger_us_per_episode']['feedback']:.0f} | {m['counts_per_episode']['missed_ticks']:.2f} |")
    edges = next(iter(results["arms"].values()))["mechanism"]["wait_edges_us"]
    bounds = ["<" + str(edges[0])] + [f"{a}–{b}" for a, b in zip(edges, edges[1:])] + ["≥" + str(edges[-1])]
    lines += ["", "从帧的首个结果到其数据帧开始的等待（许可分段，帧数）：", "",
              "| 臂 | " + " | ".join(f"{b} µs" for b in bounds) + " |", "| --- |" + " ---: |" * len(bounds)]
    for arm, entry in _arms(results):
        waits = [0] * len(bounds)
        for histogram in entry["mechanism"]["waits_us"].values():
            waits = [a + b for a, b in zip(waits, histogram)]
        lines.append(f"| {ARM_ZH[arm]} | " + " | ".join(str(w) for w in waits) + " |")
    r = results["reconstruction"]
    lines += ["", f"### {number}.6　手工重建（回合 {r['episode']}）", "",
              "| 格 | J（完整精度） |", "| --- | ---: |"]
    for cell in ("exclusive-silent", "exclusive-quantized", "progressive-silent", "progressive-quantized"):
        lines.append(f"| {ARM_ZH[cell]} | {r['costs'][cell]!r} |")
    lines += ["", f"V（互斥）= {r['V_exclusive']!r}，V（渐进）= {r['V_progressive']!r}，I = {r['I']!r}；"
              f"末步舍入为 {_num(r['V_exclusive'], 8, True)}、{_num(r['V_progressive'], 8, True)}、{_num(r['I'], 8, True)}。"
              f"单位与 J 相同（每拍归一化代价）；与分析入口的逐回合值逐位一致：{_yes(all(r['matches'].values()))}。", ""]
    if "frozen_era" in results:
        f = results["frozen_era"]
        lines += [f"与冻结时代码写出的 `results.json` 相比：{f['compared']} 个区间{'全部相同' if f['identical'] else '有差异：' + '，'.join(f['differences'])}；"
                  f"H3 前件由“{VERDICT_ZH[f['frozen_H3_antecedent']]}”更正为“{VERDICT_ZH[f['corrected_H3_antecedent']]}”。", ""]
    return lines


def render_tables(original: dict | None, revision: dict | None, summary: dict, selection: dict, opportunity: dict,
                  original_tuning: dict, revision_tuning: dict | None) -> str:
    lines = ["# STUDY-003 结果表（审查后修订）", "",
             "本文件由 `tools/run_study3.py tables` 生成：原冻结一轮的更正分析来自 `studies/study_003/revision/original.json`，"
             "补充研究来自 `studies/study_003/revision/results.json`，感知、机会统计与调参记录都按对应协议核对摘要后读取。"
             "感知耗时为本机墙钟测量（主工况按处理器倍数放大），闭环量均为虚拟时间。首次交付的 `studies/study_003/tables.md` 保持原样。", ""]
    lines += sensing_lines(summary, selection, opportunity)
    if original is not None:
        lines += ["## 3　原冻结一轮（协议 `a82f911`），按更正的分析入口重读", ""]
        lines += tuning_lines(original_tuning, s3.CELLS, "3.0")
        lines += round_lines(original, "3.1", "原冻结一轮")
    if revision is not None and revision_tuning is not None:
        lines += ["## 4　补充研究（裁决 0006，修订协议）", ""]
        lines += tuning_lines(revision_tuning, rev.TUNED, "4.0")
        lines += capability_lines(revision_tuning)
        lines += round_lines(revision, "4.1", "补充研究")
    return "\n".join(lines)


def command_tables(args: argparse.Namespace) -> int:
    try:
        original_protocol_path, original_protocol = Path(args.original_protocol), read_json(Path(args.original_protocol))
        original = read_json(Path(args.original_results))
        same_protocol(original, original_protocol_path, "original reanalysis")
        original_tuning = lp.read_gz(verified(original_protocol, "tuning")["tuning"])
        revision = revision_tuning = None
        reference = original_protocol
        if Path(args.results).exists():
            protocol_path = Path(args.protocol)
            protocol = read_json(protocol_path)
            revision = read_json(Path(args.results))
            same_protocol(revision, protocol_path, "revision results")
            revision_tuning = lp.read_gz(verified(protocol, "tuning")["tuning"])
            reference = protocol
        summary, selection = sensing(reference)
        opportunity = read_json(verified(reference, "opportunity")["opportunity"])
    except (IntegrityError, KeyError, FileNotFoundError) as error:
        print(f"tables stopped: {type(error).__name__}: {error}")
        return 2
    text = render_tables(original, revision, summary, selection, opportunity, original_tuning, revision_tuning)
    Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    print(f"tables -> {args.out}")
    return 0


# --- the same-prefix replay: a grant before and after the refinement ------------------------------------------

TRACE_NAMESPACE = "study003-trace"


def _frame_story(result, group: int, frame: int) -> dict:
    """What happened to one frame: its sample, results, transaction and delivery, from a traced run."""
    row = next(r for r in result.trace["rows"] if r.get("frame") == frame and r["group"] == group)
    transaction = next((t for t in result.trace["transactions"] if t["station"] == f"leader{group}"
                        and t["frame"] == frame), None)
    return {"sample_us": row["sample_us"], "action": row["action"], "view": row["view"],
            "service_us": row["service_us"], "published": row["published"], "delivered": row["delivered"],
            "transaction": transaction}


def _window(result, start: int, end: int) -> list[dict]:
    return [f for f in result.trace["frames"] if f["start_us"] is not None and f["end_us"] is not None
            and f["end_us"] >= start and f["start_us"] <= end]


def same_prefix_trace(protocol: dict, episode: int = 0, group: int = 2, profile_path: Path | None = None) -> dict:
    """A frame whose coarse result goes on the air because the grant comes before its refinement, replayed from
    the same prefix with one hidden background transaction queued just ahead of the frame's request, so that
    the grant comes after the refinement and the refined result goes instead. The leader decides before the
    added arrival: its view is the same in both runs."""
    main = protocol["main_condition"]
    config = s3.config_from_dict(main["config"])
    method = s3.method_from_dict(s3.cell_method("progressive-silent", s3.anchor_policy("progressive"),
                                                main["thresholds_us"]))
    profile = s3.load_profile(profile_path or s3.PROFILE_PATH)
    scenario = make_scenario(config, TRACE_NAMESPACE, main["name"], episode)
    first = run_episode(config, scenario, method, profile, trace=True)
    chosen = None
    for row in sorted((r for r in first.trace["rows"] if r.get("group") == group and "frame" in r),
                      key=lambda r: r["frame"]):
        published = dict((path, at) for at, path in row["published"])
        if (row["frame"] >= config.warmup_ticks + 10 and row["action"] == Action.PROGRESSIVE.value
                and row["delivered"] and row["delivered"][1] == "fast" and "refine" in published):
            chosen = row
            break
    if chosen is None:
        raise RuntimeError("no frame sent its coarse result in this episode")
    frame = chosen["frame"]
    coarse_at = dict((path, at) for at, path in chosen["published"])["fast"]
    added = (coarse_at - 1, 300, "bg0")
    busy = replace(scenario, background=tuple(sorted(scenario.background + (added,))))
    second = run_episode(config, busy, method, profile, trace=True)
    a, b = _frame_story(first, group, frame), _frame_story(second, group, frame)
    start, end = a["sample_us"] - 500, a["sample_us"] + 4500
    return {"namespace": TRACE_NAMESPACE, "condition": main["name"], "episode": episode, "group": group,
            "frame": frame, "method": method.describe(), "added_background": {"ready_us": added[0], "bytes": added[1],
                                                                              "station": added[2]},
            "same_view": a["view"] == b["view"] and a["action"] == b["action"],
            "runs": {"grant_before_refinement": a, "grant_after_refinement": b},
            "window_us": [start, end],
            "channel": {"grant_before_refinement": _window(first, start, end),
                        "grant_after_refinement": _window(second, start, end)},
            "control_ticks_us": [t for t in range(0, config.ticks * config.period_us, config.period_us) if start <= t <= end]}


def command_trace(args: argparse.Namespace) -> int:
    protocol_path = Path(args.protocol)
    try:
        protocol = read_json(protocol_path)
        profile = verified(protocol, "profile")["profile"]
    except (IntegrityError, KeyError, FileNotFoundError) as error:
        print(f"trace stopped: {type(error).__name__}: {error}")
        return 2
    document = same_prefix_trace(protocol, args.episode, args.group, profile)
    document.update(protocol_sha256=sha256_file(protocol_path), profile_sha256=sha256_file(profile))
    write_json(Path(args.out), document)
    a, b = document["runs"]["grant_before_refinement"], document["runs"]["grant_after_refinement"]
    print(f"frame {document['frame']} of group {document['group']}: same view {document['same_view']}; "
          f"without the hidden arrival {a['delivered']}, with it {b['delivered']} -> {args.out}")
    return 0


# --- small replay and the STUDY-001 anchor ---------------------------------------------------------------------


def command_replay(args: argparse.Namespace) -> int:
    """From scenario generation to the main metric on a few held-out episodes: every frozen arm rerun and its
    outcome compared field by field with the committed record, then V and I of those episodes."""
    protocol_path = Path(args.protocol)
    try:
        protocol = read_json(protocol_path)
        by_arm = load_records(protocol, sha256_file(protocol_path), Path(args.heldout))
        paths = verified(protocol, "profile", "anchor_profile")
    except (IntegrityError, KeyError, FileNotFoundError) as error:
        print(f"replay stopped: {type(error).__name__}: {error}")
        return 2
    first = protocol["heldout"]["episodes"][0]
    episodes = list(range(first, first + args.episodes))
    main = protocol["main_condition"]
    tasks = [s3._task([arm, e], main["config"], protocol["heldout"]["namespace"], main["name"], e,
                      protocol["arms"][arm]["method"], profile=protocol["arms"][arm]["profile"],
                      keep=list(OUTCOME_FIELDS), diagnose=protocol["heldout"]["diagnose"])
             for arm in protocol["arm_order"] for e in episodes]
    started = time.perf_counter()
    runs = s3.run_pool(tasks, args.workers, {"ladder": str(paths["profile"]), "anchor": str(paths["anchor_profile"])})
    differences = []
    for run in runs:
        arm, episode = run["key"]
        stored = by_arm[arm][episode]
        for field in OUTCOME_FIELDS:
            if run.get(field) != stored.get(field):
                differences.append([arm, episode, field])
    costs = {arm: {r["key"][1]: r["cost"] for r in runs if r["key"][0] == arm} for arm in protocol["arm_order"]}
    values = rev.contrast_series(protocol["contrasts"]["primary"], costs, episodes)
    document = {"protocol_sha256": sha256_file(protocol_path), "episodes": episodes, "runs": len(runs),
                "wall_s": time.perf_counter() - started, "identical": not differences, "differences": differences,
                "V_exclusive": values["V_exclusive"], "V_progressive": values["V_progressive"], "I": values["I"]}
    write_json(Path(args.out), document)
    print(f"replayed {len(runs)} runs of episodes {episodes}: identical to the records {not differences}; "
          f"I = {[round(v, 8) for v in values['I']]} -> {args.out}")
    return 0 if not differences else 1


def command_check_anchor(args: argparse.Namespace) -> int:
    """Rerun STUDY-001's frozen held-out plan with this code: the anchor profile with its frozen arms. Equal
    outcome digests show that every cost, metric, count and ledger is unchanged."""
    from .study import PROFILE_PATH as ANCHOR_PROFILE, config_from, outcomes_digest, planned_episodes, run_tasks, task
    from .study import source_digest

    root = Path("studies") / "study_001"
    protocol = read_json(root / "protocol.json")
    expected = read_json(root / "corrected" / "heldout_comparison.json")
    held = protocol["heldout"]
    tasks = [task(config_from(protocol, condition), condition, held["namespace"], episode, method, held["fidelity"],
                  {"run_id": "study003-check"})
             for condition in protocol["conditions"] for method in protocol["arms"][condition].values()
             for episode in planned_episodes(protocol, condition)]
    started = time.perf_counter()
    records = run_tasks(tasks, args.workers, ANCHOR_PROFILE)
    found = outcomes_digest(records)
    summary = {"source_sha256": source_digest(), "run_sha256": s3.run_digest(), "runs": len(records),
               "failed_runs": sum(r["status"] != "ok" for r in records), "wall_s": time.perf_counter() - started,
               "workers": args.workers, "outcomes_sha256": found,
               "recorded_rerun_outcomes_sha256": expected["rerun_outcomes_sha256"],
               "same": found == expected["rerun_outcomes_sha256"]}
    write_json(Path(args.out), summary)
    print(summary)
    return 0 if summary["same"] else 1


# --- figures -------------------------------------------------------------------------------------------------


def sensing_figure(summary: dict, selection: dict) -> str:
    wp, front = selection["working_point"], set(selection["front"])
    coarse_points, refine_points = [], []
    for name, entry in summary["candidates"].items():
        c, r = entry["coarse"]["weighted"], entry["refine"]["weighted"]
        series = 0 if name in front else 1
        tip = f"{name}: 粗级 RMS {c['sent_rms_mm']:.3f} mm, {c['time_us']['p50']:.0f} µs; 精化 RMS {r['sent_rms_mm']:.4f} mm, 增量 {r['time_us']['p50']:.0f} µs"
        coarse_points.append({"x": c["time_us"]["p50"], "y": c["sent_rms_mm"], "series": series, "tip": tip,
                              "emphasis": name == wp, "label": "工作点" if name == wp else ""})
        refine_points.append({"x": r["time_us"]["p50"], "y": r["sent_rms_mm"], "series": series, "tip": tip,
                              "emphasis": name == wp, "label": "工作点" if name == wp else ""})
    legacy = summary["legacy"]
    lc, lr, pr = legacy["coarse"]["weighted"], legacy["refine"]["weighted"], summary["precise"]["weighted"]
    anchor_coarse = {"x": lc["time_us"]["p50"], "y": lc["sent_rms_mm"], "tip": f"STUDY-001 快路径：{lc['sent_rms_mm']:.3f} mm（2 mm 报文）",
                     "label": "旧快路径"}
    anchor_refine = {"x": lr["time_us"]["p50"], "y": lr["sent_rms_mm"], "tip": f"STUDY-001 精化：{lr['sent_rms_mm']:.4f} mm",
                     "label": "旧精化"}
    precise = {"x": pr["time_us"]["p50"], "y": pr["sent_rms_mm"], "tip": f"直接精路径：{pr['sent_rms_mm']:.4f} mm，{pr['time_us']['p50']:.0f} µs",
               "label": "直接精"}
    order = lambda points: sorted(points, key=lambda p: p["series"], reverse=True)
    panels = [{"title": "粗级：首个结果的精度与耗时", "x_label": "加权中位耗时（µs，本机墙钟）", "y_label": "传输后 RMS（mm，对数）",
               "y_log": True, "series": [{"series": 1, "points": [p for p in order(coarse_points) if p["series"] == 1]},
                                         {"series": 0, "points": [p for p in coarse_points if p["series"] == 0]},
                                         {"series": 2, "points": [anchor_coarse]}]},
              {"title": "精化：复用后的增量与精度", "x_label": "加权中位耗时（µs，本机墙钟）", "y_label": "传输后 RMS（mm，对数）",
               "y_log": True, "x_log": True,
               "series": [{"series": 1, "points": [p for p in refine_points if p["series"] == 1]},
                          {"series": 0, "points": [p for p in refine_points if p["series"] == 0]},
                          {"series": 2, "points": [anchor_refine]}, {"series": 3, "points": [precise]}]}]
    return svgplot.xy_panels(panels, title="54 个多精度候选在 STUDY-001 同一批 640 帧上的实测",
                             subtitle=f"按预登记规则选出工作点 {wp}；每点悬停可见数值",
                             legend=[(0, "可行且非支配"), (1, "其他候选"), (2, "STUDY-001 锚点"), (3, "直接精路径")])


def opportunity_figure(opportunity: dict, band: list) -> str:
    by_load: dict = {}
    for name, entry in opportunity["conditions"].items():
        by_load.setdefault(entry["load"], []).append((entry["cpu_scale"], entry["in_time_share"], name))
    main = opportunity["outcome"]["main"]
    series = []
    for index, (load, points) in enumerate(sorted(by_load.items())):
        series.append({"series": index, "line": True, "points": [
            {"x": scale, "y": q, "tip": f"负载 {load}、处理器 ×{scale:g}：q = {q:.3f}", "emphasis": name == main,
             "label": "主工况" if name == main else ""} for scale, q, name in sorted(points)]})
    panel = {"title": "按时精化份额 q 与处理器时间倍数", "x_label": "处理器时间倍数（相对本机实测）", "y_label": "q",
             "band": (band[0], band[1], f"重叠区间 [{band[0]}, {band[1]}]"), "series": series}
    return svgplot.xy_panels([panel], title="主工况由机会统计选出", columns=1,
                             subtitle="始终渐进、静默臂，每工况 10 个独立校准回合；阴影为预登记的重叠区间",
                             legend=[(i, f"Poisson 负载 {load}") for i, load in enumerate(sorted(by_load))])


def _row(results: dict, name: str, label: str, kind: str, series: int = 0) -> dict:
    entry = results["contrasts"][name][kind]
    return {"label": label, "mean": entry["mean"], "low": entry["low"], "high": entry["high"], "series": series,
            "tip": f"{CONTRAST_ZH[name]}：{_interval(entry, 6)}"}


def contrasts_figure(results: dict) -> str:
    """The original round, as the first delivery drew it."""
    delta = results["delta_J"]
    row = lambda name, label, kind, series=0: _row(results, name, label, kind, series)
    panels = [
        {"title": f"主比较（{results['level']:.2%} 区间）", "rows": [row("V_exclusive", "V（互斥）", "adjusted"),
                                                                   row("V_progressive", "V（渐进）", "adjusted"),
                                                                   row("I", "交互差 I", "adjusted", 1)]},
        {"title": "V 的分解（95%）", "rows": [row("content_exclusive", "内容（互斥）", "nominal"),
                                            row("occupancy_exclusive", "占用与响应（互斥）", "nominal"),
                                            row("content_progressive", "内容（渐进）", "nominal", 1),
                                            row("occupancy_progressive", "占用与响应（渐进）", "nominal", 1)]},
        {"title": "诊断与参照（95%）", "rows": [row("free_value_exclusive", "免费符号（互斥）", "nominal", 2),
                                             row("free_value_progressive", "免费符号（渐进）", "nominal", 2),
                                             row("refinement_silent", "精化效应（静默）", "nominal", 3),
                                             row("silent_rule_vs_always_precise", "静默规则对始终精", "nominal", 3),
                                             row("anchor_vs_working_point", "旧轮廓对工作点", "nominal", 3)]},
    ]
    return svgplot.interval_panels(panels, title="留出回合的配对差，正值有利于减号后的臂",
                                   subtitle=f"阴影为 ±δ_J = ±{delta}；{results['episodes']['complete']} 个完整回合",
                                   x_label="J 的配对差", band=delta, columns=1)


def revision_contrasts_figure(results: dict) -> str:
    """The supplementary round: the primary contrasts and the three-term decomposition of each V."""
    delta = results["delta_J"]
    row = lambda name, label, kind, series=0: _row(results, name, label, kind, series)
    panels = [{"title": f"主比较（{results['level']:.2%} 区间）",
               "rows": [row("V_exclusive", "V（互斥）", "adjusted"), row("V_progressive", "V（渐进）", "adjusted"),
                        row("I", "交互差 I", "adjusted", 1)]}]
    for index, actions in enumerate(("exclusive", "progressive")):
        name = {"exclusive": "互斥", "progressive": "渐进"}[actions]
        panels.append({"title": f"{name}：V = (S − N) + (N − M) + (M − Q)（95%）",
                       "rows": [row(f"occupancy_response_{actions}", "S − N 占用与选策", "nominal", index),
                                row(f"rule_under_constant_{actions}", "N − M 常量下两规则", "nominal", index),
                                row(f"content_fixed_rule_{actions}", "M − Q 固定规则的内容", "nominal", index),
                                row(f"content_independent_{actions}", "N − Q 等占用独立选策", "nominal", 2)]})
    panels.append({"title": "诊断与参照（95%）",
                   "rows": [row("free_value_exclusive", "免费符号（互斥）", "nominal", 2),
                            row("free_value_progressive", "免费符号（渐进）", "nominal", 2),
                            row("refinement_silent", "精化效应（静默）", "nominal", 3),
                            row("silent_rule_vs_always_precise", "静默规则对始终精", "nominal", 3)]})
    return svgplot.interval_panels(panels, title="补充研究：留出回合的配对差，正值有利于减号后的臂",
                                   subtitle=f"阴影为 ±δ_J = ±{delta}；{results['episodes']['complete']} 个完整回合；"
                                            "S、N、Q、M 为静默、空广播、量化与常量符号臂",
                                   x_label="J 的配对差", band=delta, columns=1)


def mechanism_figure(results: dict, title: str = "各臂每帧最终上信道的结果") -> str:
    rows = []
    for arm, entry in _arms(results):
        m = entry["mechanism"]
        sent = {}
        for key, value in m["sent"].items():
            path = key.split("|")[1]
            sent[path] = sent.get(path, 0) + value
        total = sum(sent.values()) or 1
        shares = [sent.get(p, 0) / total for p in ("precise", "refine", "fast", "none")]
        names = ("精路径结果", "精化结果", "粗结果", "未上信道")
        rows.append({"label": ARM_ZH[arm], "values": shares,
                     "tips": [f"{ARM_ZH[arm]}：{n} {s:.1%}" for n, s in zip(names, shares)]})
    return svgplot.stacked_bars(rows, title=title, x_label="占已决定帧的份额",
                                subtitle="完整留出回合的计分期合计；暗帧计入精路径",
                                categories=[(0, "精路径结果"), (1, "精化结果"), (2, "粗结果"), (3, "未上信道")])


def trace_figure(document: dict) -> str:
    lanes, markers = [], []
    names = {"grant_before_refinement": "无隐藏到达", "grant_after_refinement": "加一笔隐藏到达"}
    for index, key in enumerate(("grant_before_refinement", "grant_after_refinement")):
        story = document["runs"][key]
        published = dict((path, at) for at, path in story["published"])
        coarse_end = published.get("fast")
        spans = []
        if coarse_end is not None:
            spans.append({"start": coarse_end - story["service_us"]["fast"], "end": coarse_end, "series": 0,
                          "tip": f"粗级 {story['service_us']['fast']} µs，就绪 {coarse_end / 1000:.3f} ms"})
            refine_end = published.get("refine")
            if refine_end is not None:
                spans.append({"start": coarse_end, "end": refine_end, "series": 1,
                              "tip": f"精化 {story['service_us']['refine']} µs，就绪 {refine_end / 1000:.3f} ms"})
        lanes.append({"label": f"{names[key]}：处理器", "spans": spans})
        channel = []
        for frame in document["channel"][key]:
            if frame["kind"] == "data" and frame["source"] == f"leader{document['group']}":
                series = 1 if frame["path"] == "refine" else 0
                what = "精化结果" if frame["path"] == "refine" else "粗结果"
            elif frame["kind"] == "data":
                series, what = 2, "背景数据"
            else:
                series, what = 3, {"request": "申请", "grant": "许可", "ack": "确认", "feedback": "广播"}[frame["kind"]]
            channel.append({"start": frame["start_us"], "end": frame["end_us"], "series": series,
                            "tip": f"{what} {frame['source']} {frame['start_us'] / 1000:.3f}–{frame['end_us'] / 1000:.3f} ms"})
        lanes.append({"label": f"{names[key]}：信道", "spans": channel})
        markers.append({"t": story["sample_us"], "lane": 2 * index, "shape": "dot",
                        "tip": f"第 {document['frame']} 帧采样 {story['sample_us'] / 1000:.3f} ms，决定相同"})
        if story["transaction"] and story["transaction"]["data_start_us"] is not None:
            markers.append({"t": story["transaction"]["data_start_us"], "lane": 2 * index + 1, "shape": "triangle",
                            "tip": f"数据开始 {story['transaction']['data_start_us'] / 1000:.3f} ms：首次许可"})
    start, end = document["window_us"]
    return svgplot.timeline(lanes, title=f"同一前缀上许可早于与晚于精化完成：组 {document['group']} 第 {document['frame']} 帧",
                            subtitle="始终渐进；右侧加入一笔在粗结果前 1 µs 到达、对引导车不可见的 300 字节背景事务",
                            start_us=start, end_us=end, ticks_us=document["control_ticks_us"],
                            categories=[(0, "粗级 / 粗结果"), (1, "精化 / 精化结果"), (2, "背景数据"), (3, "协议帧")],
                            markers=markers, marker_legend=[("dot", "采样与决定"), ("triangle", "数据开始")],
                            wide_labels=True)


def command_figures(args: argparse.Namespace) -> int:
    out = Path(args.out)
    try:
        protocol_path = Path(args.protocol)
        protocol = read_json(protocol_path)
        summary, selection = sensing(protocol)
        paths = verified(protocol, "opportunity", "plan")
        opportunity = read_json(paths["opportunity"])
        band = read_json(paths["plan"])["opportunity"]["in_time_band"]
        figures = {"study003_sensing.svg": sensing_figure(summary, selection),
                   "study003_opportunity.svg": opportunity_figure(opportunity, band)}
        if Path(args.original_results).exists():
            original = read_json(Path(args.original_results))
            same_protocol(original, Path(args.original_protocol), "original reanalysis")
            figures["study003_contrasts.svg"] = contrasts_figure(original)
            figures["study003_mechanism.svg"] = mechanism_figure(original)
        if Path(args.results).exists():
            results = read_json(Path(args.results))
            same_protocol(results, protocol_path, "revision results")
            figures["study003_revision_contrasts.svg"] = revision_contrasts_figure(results)
            figures["study003_revision_mechanism.svg"] = mechanism_figure(results, "补充研究：各臂每帧最终上信道的结果")
        if Path(args.trace).exists():
            trace = read_json(Path(args.trace))
            same_protocol(trace, protocol_path, "trace")
            if trace.get("profile_sha256") != sha256_file(verified(protocol, "profile")["profile"]):
                raise IntegrityError("the trace ran another profile than the protocol froze")
            figures["study003_trace.svg"] = trace_figure(trace)
    except (IntegrityError, KeyError, FileNotFoundError) as error:
        print(f"figures stopped: {type(error).__name__}: {error}")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    for name, text in figures.items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"figures {sorted(figures)} -> {out}")
    return 0


# --- the rehearsal -------------------------------------------------------------------------------------------


def command_dry_run(args: argparse.Namespace) -> int:
    """The supplementary held-out stage and its analysis on spare episodes of another namespace, before freezing."""
    tuning, pilot = lp.read_gz(rev.TUNING_PATH), lp.read_gz(rev.PILOT_PATH)
    protocol = rev.build_protocol(tuning, pilot, s3.main_condition(), workers=args.workers, memory_limit_mb=0,
                                  namespace=rev.NAMESPACES["dry_run"], episodes=rev.BUDGET["dry_run_episodes"])
    out = Path(args.out)
    write_json(out / "protocol.json", protocol)
    protocol_sha = sha256_file(out / "protocol.json")
    manifest = s3.run_heldout(protocol, protocol_sha, {"freeze_commit": None, "head_commit": None}, args.workers, out,
                              run_id="dry-run")
    results = analyze(protocol, protocol_sha, out)
    write_json(out / "results.json", results)
    print(f"dry run: {manifest['runs']} runs in {manifest['wall_s']:.0f} s; analysis of "
          f"{results['episodes']['complete']} complete episodes -> {out}")
    return 0


def register(commands) -> None:
    """Add this module's subcommands to the STUDY-003 command line."""
    p = commands.add_parser("dry-run", help="rehearse the supplementary held-out stage and its analysis")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(s3.RUNS_DIR / "rev-dryrun"))
    p.set_defaults(run=command_dry_run)
    p = commands.add_parser("analyze", help="check held-out records and inputs against a protocol and compute results")
    p.add_argument("--protocol", default=str(rev.PROTOCOL_PATH))
    p.add_argument("--heldout", default=str(rev.HELDOUT_DIR))
    p.add_argument("--out", help="override the default output for the selected round")
    p.add_argument("--compare-frozen", default="", help="frozen-era results of the same protocol to compare with")
    p.add_argument("--original", action="store_true",
                   help="reanalyse the original freeze into revision/original.json and compare with its results.json")
    p.set_defaults(run=command_analyze)
    p = commands.add_parser("tables", help="render both rounds' tables")
    p.add_argument("--original-protocol", default=str(s3.PROTOCOL_PATH))
    p.add_argument("--original-results", default=str(ORIGINAL_REANALYSIS_PATH))
    p.add_argument("--protocol", default=str(rev.PROTOCOL_PATH))
    p.add_argument("--results", default=str(RESULTS_PATH))
    p.add_argument("--out", default=str(TABLES_PATH))
    p.set_defaults(run=command_tables)
    p = commands.add_parser("figures", help="draw the report's figures")
    p.add_argument("--protocol", default=str(rev.PROTOCOL_PATH))
    p.add_argument("--original-protocol", default=str(s3.PROTOCOL_PATH))
    p.add_argument("--original-results", default=str(ORIGINAL_REANALYSIS_PATH))
    p.add_argument("--results", default=str(RESULTS_PATH))
    p.add_argument("--trace", default=str(TRACE_PATH))
    p.add_argument("--out", default=str(FIGURES_DIR))
    p.set_defaults(run=command_figures)
    p = commands.add_parser("trace", help="replay one frame from the same prefix with the grant before and after "
                                          "its refinement")
    p.add_argument("--protocol", default=str(rev.PROTOCOL_PATH))
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--group", type=int, default=2)
    p.add_argument("--out", default=str(TRACE_PATH))
    p.set_defaults(run=command_trace)
    p = commands.add_parser("replay", help="rerun a few held-out episodes from scenario generation to V and I")
    p.add_argument("--protocol", default=str(rev.PROTOCOL_PATH))
    p.add_argument("--heldout", default=str(rev.HELDOUT_DIR))
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(s3.RUNS_DIR / "replay.json"))
    p.set_defaults(run=command_replay)
    p = commands.add_parser("check-anchor", help="rerun STUDY-001's frozen held-out plan with this code")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(ANCHOR_CHECK_PATH))
    p.set_defaults(run=command_check_anchor)
