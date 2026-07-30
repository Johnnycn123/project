"""STUDY-005 rehearsal, analysis, tables, figures and replays. Nothing here can change a run: the run digest leaves this
module out.

A bundle of runs is accepted only when its manifest, its files and every record agree with the protocol: the manifest's
protocol, code, label and scope; each file inside the directory with its digest and recomputed content digest; exactly
the planned arms and episodes, each record of the planned method, finished and of finite cost. Anything else stops the
command with status 2 and writes nothing.

The results keep four kinds of number apart: the deployable comparison of independently calibrated rules on held-out
episodes (G and its parts), confidence statements about them, the fixed rule R*'s budget curves and the per-opportunity
estimates of decision 0007, and identities that must hold exactly.
"""

from __future__ import annotations

import argparse
import statistics
import math
import random
from pathlib import Path

from . import ladder_profile as lp
from . import marginal
from . import stats, svgplot
from . import study3 as s3
from . import study5 as s5
from . import study5_run as r5
from .calibration import derive_seed
from .fleet import FEEDBACK_AGE_EDGES_US, make_scenario, run_episode
from .numeric import ordered_sum
from .study import config_from_dict, digest, method_from_dict, read_json, sha256_file, write_json

RESULTS_PATH = s5.STUDY_DIR / "results.json"
TABLES_PATH = s5.STUDY_DIR / "tables.md"
REPLAY_PATH = s5.STUDY_DIR / "replay.json"
DRYRUN_DIR = s5.STUDY_DIR / "dryrun"
FIGURES_DIR = Path("docs") / "reports" / "figures"
OUTCOME_KEYS = ("episode", "status", "cost", "ledger", "counts")


class IntegrityError(ValueError):
    """An input is not exactly what the protocol froze or planned; nothing is published from it."""


# --- loading ---------------------------------------------------------------------------------------------------------


def check_inputs(protocol: dict) -> None:
    for name, entry in protocol["inputs"]["files"].items():
        path = Path(entry["path"])
        if not path.is_file() or sha256_file(path) != entry["sha256"]:
            raise IntegrityError(f"input {name} ({entry['path']}) is not the one the protocol froze")


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def count(value):
    return type(value) is int and value >= 0


def check_record(row, config, plan, arm):
    e = row["episode"]
    if "opportunity" not in row or digest(row["opportunity"]) != digest(plan.get("opportunities", {}).get(e)):
        raise IntegrityError(f"{arm} {e}: wrong opportunity or intervention")
    if (row.get("status") != "ok" or not number(row.get("cost")) or row["cost"] < 0
            or not number(row.get("wall_s")) or row["wall_s"] < 0):
        raise IntegrityError(f"{arm} {e}: invalid status, time or cost")
    ledger = row["ledger"]
    fields = ("request", "grant", "data", "ack", "feedback", "idle")
    start, end = ledger["window_us"]
    if (not all(count(ledger[k]) for k in fields) or not count(start) or not count(end)
            or end <= start or sum(ledger[k] for k in fields) != end - start
            or not count(ledger["sensing_data"]) or ledger["sensing_data"] > ledger["data"]
            or not all(count(v) and v <= end - start for v in ledger["cpu_busy"])):
        raise IntegrityError(f"{arm} {e}: invalid airtime ledger")
    if config is None:
        return
    period, groups = config["period_us"], config["groups"]
    if ((start, end) != (config["warmup_ticks"] * period, config["ticks"] * period)
            or len(ledger["cpu_busy"]) != groups):
        raise IntegrityError(f"{arm} {e}: wrong time window or group count")
    if plan.get("heldout"):
        costs, counts = row["group_costs"], row["counts"]
        if (counts["fast"] + counts["precise"] + counts["progressive"] + counts["skipped_cpu"] != counts["frames"]
                or len(costs) != groups or not all(map(number, costs)) or ordered_sum(costs) / groups != row["cost"]
                or not all(map(count, counts.values())) or counts["frames"] != groups * config["ticks"]
                or counts["measurements_duplicate"] or row["metrics"]["worst_group_cost"] != max(costs)
                or (plan["detailed"] and not row.get("diagnostics"))):
            raise IntegrityError(f"{arm} {e}: invalid episode totals")
    mode = plan.get("feedback")
    if mode is None:
        return
    log = row["feedback_log"]
    if mode == "silent":
        if log is not None or ledger["feedback"]:
            raise IntegrityError(f"{arm} {e}: feedback on a silent channel")
        return
    if not isinstance(log, dict):
        raise IntegrityError(f"{arm} {e}: missing feedback log")
    totals = ("opportunities", "opened", "delivered", "masked", "wait_us", "delivery_us")
    arrived = log["delivered"] + log["masked"]
    decisions, changed = log["decisions"], log["changed"]
    width = config["overhead_us"] + math.ceil(8 * (config["header_bytes"] + config["feedback_bytes"])
                                              / config["rate_bits_per_us"])
    if (not all(count(log[k]) for k in totals)
            or log["opportunities"] != plan["frame"] or not arrived <= log["opened"] <= plan["frame"]
            or (plan["p"] in (0, 1) and log["opened"] != plan["p"] * plan["frame"])
            or (log["delivered"] if mode == "masked" else log["masked"])
            or log["delivery_us"] != log["wait_us"] + arrived * width
            or ledger["feedback"] > log["opened"] * width
            or log["age_edges_us"] != list(FEEDBACK_AGE_EDGES_US)
            or not set(decisions) <= {"none", *(str(i) for i in range(len(FEEDBACK_AGE_EDGES_US) + 1))}
            or not all(map(count, decisions.values())) or sum(decisions.values()) > groups * ((end - start) // period)
            or any(k == "none" or not count(v) or v > decisions.get(k, 0) for k, v in changed.items())):
        raise IntegrityError(f"{arm} {e}: inconsistent feedback log")


def load_bundle(directory: Path, label: str, protocol: dict, protocol_sha: str, planned: dict, scope: dict) -> dict:
    """``planned`` maps role -> arm -> {"episodes": [...], "methods": {episode: method digest}}."""
    manifest_path = directory / f"{label}-manifest.json"
    if not manifest_path.is_file():
        raise IntegrityError(f"no manifest {manifest_path}")
    manifest = read_json(manifest_path)
    if manifest.get("protocol_sha256") != protocol_sha or manifest.get("run_sha256") != protocol["inputs"]["run_sha256"]:
        raise IntegrityError(f"{label}: the runs are not of this protocol and code")
    expected_runs = sum(len(a["episodes"]) for arms in planned.values() for a in arms.values())
    if (not count(manifest.get("runs")) or not count(manifest.get("failed_runs"))
            or manifest.get("label") != label or any(manifest.get(k) != v for k, v in scope.items())
            or manifest.get("runs") != expected_runs or manifest.get("failed_runs") != 0
            or set(manifest.get("files", {})) != set(planned)):
        raise IntegrityError(f"{label}: the manifest does not match the planned runs")
    out = {}
    for role, arms in planned.items():
        entry = manifest["files"][role]
        path = directory / f"{label}-{role}.json.gz"
        if entry.get("path") != path.name or not path.is_file() or sha256_file(path) != entry["file_sha256"]:
            raise IntegrityError(f"{label}: {path} is missing or not the file the manifest lists")
        document = lp.read_gz(path)
        if digest_content(document) != entry["content_sha256"]:
            raise IntegrityError(f"{label}: {path} content does not match its digest")
        if ((document.get("protocol_sha256"), document.get("run_sha256"), document.get("label"), document.get("role"))
                != (protocol_sha, protocol["inputs"]["run_sha256"], label, role)):
            raise IntegrityError(f"{label}: {path} belongs to another protocol, code, label or condition")
        if any(document.get(k) != v for k, v in scope.items()):
            raise IntegrityError(f"{label}: record scope differs from the manifest")
        if set(document["arms"]) != set(arms) or set(entry["outcomes_sha256"]) != set(arms):
            raise IntegrityError(f"{label}: {path} holds arms outside or missing from the plan")
        mine = {}
        for arm, plan in arms.items():
            records = document["arms"][arm]
            if (not all(count(r.get("episode")) for r in records)
                    or [r["episode"] for r in records] != sorted(plan["episodes"])):
                raise IntegrityError(f"{label}: {arm} has episodes other than the planned ones")
            for r in records:
                if r.get("method_sha256") != plan["methods"][r["episode"]]:
                    raise IntegrityError(f"{label}: {arm} episode {r['episode']} ran another method")
                check_record(r, protocol["conditions"].get(role, {}).get("config"), plan, arm)
            if digest([{k: r.get(k) for k in OUTCOME_KEYS} for r in records]) != entry["outcomes_sha256"][arm]:
                raise IntegrityError(f"{label}: {arm} outcomes do not match the manifest")
            mine[arm] = {r["episode"]: r for r in records}
        out.update(mine)
    return out


def digest_content(document: dict) -> str:
    import hashlib
    return hashlib.sha256(lp.canonical(document)).hexdigest()


def heldout_plan(protocol: dict, episodes: list | None = None) -> dict:
    first, last = protocol["heldout"]["episodes"]
    episodes = list(range(first, last)) if episodes is None else episodes
    planned: dict = {}
    for arm, spec in protocol["arms"].items():
        method = digest(spec["method"])
        config = protocol["conditions"].get(spec["role"], {}).get("config")
        planned.setdefault(spec["role"], {})[arm] = {
            "episodes": episodes, "methods": {e: method for e in episodes}, "heldout": True,
            "detailed": spec.get("detailed"), "feedback": spec["method"]["feedback"],
            "p": (spec["method"].get("calendar") or [0])[-1],
            "frame": len(r5.opportunities(config)) if config else 0}
    return planned


def mechanism_plans(protocol: dict, role: str) -> tuple[dict, dict, list]:
    mech = protocol["mechanism"]
    rule = mech["rule"]["method"]
    c = protocol["conditions"][role]
    first, last = mech["curve"][role]
    curve_episodes = list(range(first, last))
    curve: dict = {}
    for task in r5.curve_tasks(rule, c, mech["namespace"], curve_episodes[:1], role):
        arm = task["key"][0]
        curve[arm] = {"episodes": curve_episodes, "feedback": task["method"]["feedback"],
                      "frame": len(r5.opportunities(c["config"])), "p": task["method"]["calendar"][-1],
                      "methods": {e: digest(task["method"]) for e in curve_episodes}}
    plan = r5.sample_plan(c, mech["namespace"], mech["samples"][role], mech["samples"]["first_episode"])
    worlds: dict = {f"world/{w}": {"episodes": [s["episode"] for s in plan], "methods": {}} for w in
                    ("off", "on", "mask", "constant")}
    for task in r5.world_tasks(rule, c, mech["namespace"], plan, role):
        arm, e = task["key"]
        worlds[arm]["methods"][e] = digest(task["method"])
        worlds[arm].setdefault("opportunities", {})[e] = task["opportunity"]
    return {role: curve}, {role: worlds}, plan


# --- statistics ---------------------------------------------------------------------------------------------------------


def interval(values, level: float) -> dict:
    return stats.mean_interval(values, level).as_dict()


def reading(low: float, high: float) -> str:
    if low > 0:
        return "supported"
    if high <= 0:
        return "excluded"
    return "undecided"


def g_bounds(first: list, second: list, alpha: float, *, seed: int, resamples: int) -> dict:
    """G = min of the two expectations: each paired difference gets a two-sided interval at 1 - alpha/2, so both hold
    together with probability at least 1 - alpha; G lies between the smaller lower and the smaller upper end. The
    expectations are taken first, then the minimum; per-episode minima are never averaged."""
    level = 1 - alpha / 2
    a, b = interval(first, level), interval(second, level)
    low, high = min(a["low"], b["low"]), min(a["high"], b["high"])
    n = len(first)
    draw = random.Random(seed)
    means_a, means_b = [], []
    for _ in range(resamples):
        picks = [draw.randrange(n) for _ in range(n)]
        means_a.append(ordered_sum(first[i] for i in picks) / n)
        means_b.append(ordered_sum(second[i] for i in picks) / n)
    tail = (1 - level) / 2
    q = lambda values, p: sorted(values)[min(int(p * resamples), resamples - 1)]
    boot_a = (q(means_a, tail), q(means_a, 1 - tail))
    boot_b = (q(means_b, tail), q(means_b, 1 - tail))
    boot_low, boot_high = min(boot_a[0], boot_b[0]), min(boot_a[1], boot_b[1])
    t_reading, b_reading = reading(low, high), reading(boot_low, boot_high)
    return {"first": a, "second": b, "estimate": min(a["mean"], b["mean"]), "low": low, "high": high,
            "bootstrap": {"low": boot_low, "high": boot_high, "first": list(boot_a), "second": list(boot_b),
                          "resamples": resamples},
            "reading_t": t_reading, "reading_bootstrap": b_reading,
            "reading": t_reading if t_reading == b_reading else "undecided (tails)", "level_each": level}


def paired_diagnostics(first, second):
    """Post-hoc leverage and counterexamples, outside the predeclared tests."""
    n = len(first)
    total = ordered_sum(first)
    return {"wins_both": sum(a > 0 and b > 0 for a, b in zip(first, second, strict=True)),
            "silent_difference_leave_one_out": [(total - max(first)) / (n - 1), (total - min(first)) / (n - 1)]}


def same_outcome(a: dict, b: dict) -> bool:
    return all(a.get(k) == b.get(k) for k in ("cost", "group_costs", "counts", "ledger", "metrics"))


def feedback_summary(records: dict, config: dict) -> dict:
    window = (config["ticks"] - config["warmup_ticks"]) * config["period_us"]
    n = len(records)
    total = lambda key: ordered_sum(r["feedback_log"][key] for r in records.values()) if all(
        r.get("feedback_log") for r in records.values()) else None
    out = {"airtime_us": ordered_sum(r["ledger"]["feedback"] for r in records.values()) / n}
    out["airtime_share"] = out["airtime_us"] / window
    if all(r.get("feedback_log") for r in records.values()):
        opened, delivered, masked = total("opened"), total("delivered"), total("masked")
        out.update(opened=opened / n, delivered=delivered / n, masked=masked / n,
                   delivery_rate=(delivered + masked) / opened if opened else None,
                   mean_wait_us=total("wait_us") / max(delivered + masked, 1),
                   mean_delivery_us=total("delivery_us") / max(delivered + masked, 1))
        ages: dict = {}
        changed: dict = {}
        for r in records.values():
            for k, v in r["feedback_log"]["decisions"].items():
                ages[k] = ages.get(k, 0) + v
            for k, v in r["feedback_log"]["changed"].items():
                changed[k] = changed.get(k, 0) + v
        out["ages"] = dict(sorted(ages.items()))
        out["changed"] = dict(sorted(changed.items()))
    return out


def analyze_heldout(protocol: dict, protocol_sha: str, records: dict, *, episodes: list | None = None) -> dict:
    first, last = protocol["heldout"]["episodes"]
    episodes = list(range(first, last)) if episodes is None else episodes
    cost = lambda arm: [records[arm][e]["cost"] for e in episodes]
    diff = lambda a, b: [x - y for x, y in zip(cost(a), cost(b))]
    pd = protocol["p_dagger"]
    inference = protocol["inference"]["primary"]
    results = {"protocol_sha256": protocol_sha, "run_sha256": protocol["inputs"]["run_sha256"], "episodes": len(episodes),
               "p_dagger": pd, "delta_J": s5.DELTA_J, "roles": {}}
    for role, c in protocol["conditions"].items():
        arms = {a: s for a, s in protocol["arms"].items() if s["role"] == role}
        if not arms:
            continue
        budgets = sorted({s["budget"] for s in arms.values() if s["budget"] != "0"}, key=s5.p_value)
        out = {"budgets": budgets, "per_budget": {}, "feedback": {}}
        seed = derive_seed(*inference["tails"]["seed"], role)
        if f"{role}/Q{pd}" in arms:
            g = g_bounds(diff(f"{role}/S", f"{role}/Q{pd}"), diff(f"{role}/Q1", f"{role}/Q{pd}"), 0.05, seed=seed,
                         resamples=inference["tails"]["bootstrap_resamples"])
            versus_s = g["first"]
            engineering = ("gain of delta_J" if versus_s["low"] > s5.DELTA_J else
                           "excluded" if versus_s["high"] < s5.DELTA_J else "undecided")
            out["G"] = {**g, "engineering": engineering}
            out["post_hoc"] = paired_diagnostics(diff(f"{role}/S", f"{role}/Q{pd}"),
                                                 diff(f"{role}/Q1", f"{role}/Q{pd}"))
            if "balance" in protocol:
                reference = protocol["balance"][role]["reference"]
                out["S48"] = {"arm": reference,
                              "G": g if reference == f"{role}/S" else g_bounds(
                                  diff(reference, f"{role}/Q{pd}"), diff(f"{role}/Q1", f"{role}/Q{pd}"),
                                  0.05, seed=seed, resamples=inference["tails"]["bootstrap_resamples"])}
            values = [min(x, y) for x, y in zip(diff(f"{role}/S", f"{role}/Q{pd}"), diff(f"{role}/Q1", f"{role}/Q{pd}"))]
            index = max(range(len(episodes)), key=lambda i: (values[i], -i))
            low = min(range(len(episodes)), key=lambda i: (values[i], i))
            out["closest"] = {"most_favourable": {"episode": episodes[index], "min_of_pair": values[index],
                                                  "S - Q†": diff(f"{role}/S", f"{role}/Q{pd}")[index],
                                                  "Q1 - Q†": diff(f"{role}/Q1", f"{role}/Q{pd}")[index]},
                              "least_favourable": {"episode": episodes[low], "min_of_pair": values[low]}}
        if role == "x4":
            secondary = {}
            for b in s5.INTERMEDIATE:
                a_, b_ = diff(f"{role}/S", f"{role}/Q{b}"), diff(f"{role}/Q1", f"{role}/Q{b}")
                level = 1 - 0.05 / 8
                ia, ib = interval(a_, level), interval(b_, level)
                low, high = min(ia["low"], ib["low"]), min(ia["high"], ib["high"])
                secondary[b] = {"S - Qp": ia, "Q1 - Qp": ib, "low": low, "high": high, "reading": reading(low, high)}
            readings = [v["reading"] for v in secondary.values()]
            out["secondary"] = {"per_budget": secondary,
                                "overall": ("at least one intermediate budget improves" if "supported" in readings else
                                            "every intermediate budget excluded" if all(r == "excluded" for r in readings)
                                            else "undecided")}
        out["full_vs_silent"] = interval(diff(f"{role}/S", f"{role}/Q1"), 0.95)
        out["feedback"]["S"] = feedback_summary(records[f"{role}/S"], c["config"])
        for b in budgets:
            entry = {"S - Q": interval(diff(f"{role}/S", f"{role}/Q{b}"), 0.95),
                     "S - N": interval(diff(f"{role}/S", f"{role}/N{b}"), 0.95),
                     "N - M": interval(diff(f"{role}/N{b}", f"{role}/M{b}"), 0.95),
                     "M - Q": interval(diff(f"{role}/M{b}", f"{role}/Q{b}"), 0.95),
                     "S - R": interval(diff(f"{role}/S", f"{role}/R{b}"), 0.95)}
            v = diff(f"{role}/S", f"{role}/Q{b}")
            parts = [diff(f"{role}/S", f"{role}/N{b}"), diff(f"{role}/N{b}", f"{role}/M{b}"),
                     diff(f"{role}/M{b}", f"{role}/Q{b}")]
            entry["residual"] = max(abs(v[i] - sum(p[i] for p in parts)) for i in range(len(episodes)))
            q_method = protocol["arms"][f"{role}/Q{b}"]["method"]
            ignores = not r5.reads_symbol(q_method)
            same = sum(same_outcome(records[f"{role}/M{b}"][e], records[f"{role}/Q{b}"][e]) for e in episodes)
            entry["identity_M_Q"] = {"applies": ignores, "identical": same, "holds": same == len(episodes) if ignores else None}
            if f"{role}/IQ{b}" in arms:
                same_q = sum(same_outcome(records[f"{role}/R{b}"][e], records[f"{role}/IQ{b}"][e]) for e in episodes)
                same_n = sum(same_outcome(records[f"{role}/R{b}"][e], records[f"{role}/IN{b}"][e]) for e in episodes)
                entry["identity_R"] = {"IQ": same_q, "IN": same_n, "episodes": len(episodes),
                                       "holds": same_q == same_n == len(episodes)}
            if f"{role}/PQ{b}" in arms:
                entry["periodic"] = {"S - PQ": interval(diff(f"{role}/S", f"{role}/PQ{b}"), 0.95),
                                     "PQ - Q": interval(diff(f"{role}/PQ{b}", f"{role}/Q{b}"), 0.95),
                                     "S - PR": interval(diff(f"{role}/S", f"{role}/PR{b}"), 0.95)}
            ablation = {}
            for kind in ("Q", "N"):
                cell = f"{kind}{b}"
                sides = {}
                for side in ("new", "old"):
                    sides[side] = f"{role}/{cell}/{side}" if f"{role}/{cell}/{side}" in arms else f"{role}/{cell}"
                ablation[kind] = {"new": sides["new"], "old": sides["old"],
                                  "new - old": interval(diff(sides["new"], sides["old"]), 0.95)
                                  if sides["new"] != sides["old"] else None}
            if (entry["residual"] > 1e-12 or (ignores and not entry["identity_M_Q"]["holds"])
                    or not entry.get("identity_R", {}).get("holds", True)):
                raise IntegrityError(f"{role} p={b}: failed held-out identity")
            if "balance" in protocol:
                entry["original_ablation"] = ablation
                ablation = {}
                for kind in ("Q", "N"):
                    pair = protocol["balance"][role]["paired"][kind + b]
                    sides = pair["arms"]
                    ablation[kind] = {**sides, "per_side": pair["per_side"],
                                      "new - old": interval(diff(sides["new"], sides["old"]), 0.95)}
            entry["ablation"] = ablation
            out["per_budget"][b] = entry
            for kind in ("Q", "N", "M", "R"):
                out["feedback"][f"{kind}{b}"] = feedback_summary(records[f"{role}/{kind}{b}"], c["config"])
            if f"{role}/PQ{b}" in arms:
                out["feedback"][f"PQ{b}"] = feedback_summary(records[f"{role}/PQ{b}"], c["config"])
        out["means"] = {arm: ordered_sum(cost(arm)) / len(episodes) for arm in sorted(arms)}
        results["roles"][role] = out
    return results


def paired_integral_check(integral, direct):
    """The first m of n independent draws share scenarios with the endpoint differences."""
    n, m = len(integral), len(direct)
    if not 2 <= m <= n:
        raise IntegrityError("invalid episode overlap")
    cov = statistics.covariance(integral[:m], direct)
    variance = statistics.variance(integral) / n + statistics.variance(direct) / m - 2 * cov / n
    se = math.sqrt(max(0.0, variance))
    difference = statistics.mean(integral) - statistics.mean(direct)
    return {"integral - whole": difference, "se": se, "overlap": m, "covariance": cov,
            "z": difference / se if se else None}


def analyze_mechanism(protocol: dict, curve: dict, worlds: dict, plan: list, role: str) -> dict:
    mech = protocol["mechanism"]
    first, last = mech["curve"][role]
    episodes = list(range(first, last))
    series = lambda mode, b: [curve[f"curve/{mode}/{b}"][e]["cost"] for e in episodes]
    out = {"rule": mech["rule"]["source"], "curve": {}, "curve_episodes": len(episodes)}
    for mode in r5.CURVE_MODES:
        out["curve"][mode] = {b: interval(series(mode, b), 0.95) for b in s5.BUDGETS}
    whole = [x - y for x, y in zip(series("normal", "0"), series("normal", "1"))]
    out["whole_change"] = interval(whole, 0.95)
    out["curve_parts"] = {b: {"resource F(0) - F_mask(p)": interval([x - y for x, y in zip(series("normal", "0"),
                                                                                            series("mask", b))], 0.95),
                              "information F_mask(p) - F(p)": interval([x - y for x, y in zip(series("mask", b),
                                                                                              series("normal", b))], 0.95),
                              "content F_constant(p) - F(p)": interval([x - y for x, y in zip(series("constant", b),
                                                                                              series("normal", b))], 0.95)}
                          for b in s5.BUDGETS if b != "0"}
    if [s["episode"] for s in plan[:len(episodes)]] != episodes:
        raise IntegrityError("unexpected shared episodes")
    if any(series(mode, "0") != series("normal", "0") for mode in r5.CURVE_MODES):
        raise IntegrityError("the three curves differ without broadcasts")
    rows = []
    for sample in plan:
        e = sample["episode"]
        j = {w: worlds[f"world/{w}"][e]["cost"] for w in ("off", "on", "mask", "constant")}
        n = sample["n"]
        rows.append({"p": sample["p"], "n": n, "D": j["off"] - j["on"], "occupancy": j["off"] - j["mask"],
                     "refresh": j["mask"] - j["constant"], "content": j["constant"] - j["on"]})
    scaled = {k: [r["n"] * r[k] for r in rows] for k in ("D", "occupancy", "refresh", "content")}
    out["samples"] = {"count": len(rows), "frame": mech["samples"]["frame"],
                      "zero_D": sum(r["D"] == 0 for r in rows), "zero_all": sum(all(r[k] == 0 for k in
                                                                                     ("occupancy", "refresh", "content"))
                                                                                 for r in rows),
                      "residual": max((abs(r["D"] - r["occupancy"] - r["refresh"] - r["content"]) for r in rows),
                                      default=0.0)}
    out["integral"] = {k: interval(v, 0.95) for k, v in scaled.items()}
    if out["samples"]["residual"] > 1e-12:
        raise IntegrityError("four-world decomposition failed")
    frame = rows[0]["n"]
    out["samples"].update(weight=frame, probability=1 / frame,
                          positive={k: sum(x > 0 for x in values) for k, values in scaled.items()},
                          nonzero={k: sum(x != 0 for x in values) for k, values in scaled.items()})
    out["consistency"] = paired_integral_check(scaled["D"], whole)
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    out["derivative_bins"] = {}
    for lo, hi in bins:
        mine = [r for r in rows if lo <= r["p"] < hi]
        if len(mine) > 1:
            out["derivative_bins"][f"{lo:.1f}-{hi:.1f}"] = {k: interval([r["n"] * r[k] for r in mine], 0.95)
                                                           for k in ("D", "occupancy", "refresh", "content")}
    return out


def analyze(protocol: dict, protocol_sha: str, heldout: dict, mechanism: dict | None) -> dict:
    results = analyze_heldout(protocol, protocol_sha, heldout)
    results["worked_example"] = marginal.report()
    if mechanism is not None:
        results["mechanism"] = {role: analyze_mechanism(protocol, *entry) for role, entry in mechanism.items()}
    return results


# --- tables and figures --------------------------------------------------------------------------------------------------


def _fmt(entry: dict, digits: int = 5) -> str:
    return f"{entry['mean']:+.{digits}f} [{entry['low']:+.{digits}f}, {entry['high']:+.{digits}f}]"


READING_ZH = {"supported": "支持同时改善", "excluded": "排除严格改善", "undecided": "未决",
              "undecided (tails)": "未决（t 与自助读法不一致）"}


def render_tables(protocol: dict, results: dict) -> str:
    pd = results["p_dagger"]
    lines = ["# STUDY-005 表格", "", f"由 `python -B tools/run_study5.py tables` 从冻结协议与入库记录生成。留出 "
             f"{results['episodes']} 个独立回合；p† = {pd}；δ_J = {results['delta_J']}。", ""]
    for role, out in results["roles"].items():
        lines += [f"## {role}", ""]
        if "G" in out:
            g = out["G"]
            engineering = {"excluded": "排除达到门槛", "undecided": "未决", "gain of delta_J": "超过门槛"}
            lines += ["| 量 | 估计 | 区间（各 97.5%，联合 95%） | 自助 |", "| --- | --- | --- | --- |",
                      f"| E[J(S) − J(Q†)] | {g['first']['mean']:+.5f} | [{g['first']['low']:+.5f}, {g['first']['high']:+.5f}] | "
                      f"[{g['bootstrap']['first'][0]:+.5f}, {g['bootstrap']['first'][1]:+.5f}] |",
                      f"| E[J(Q₁) − J(Q†)] | {g['second']['mean']:+.5f} | [{g['second']['low']:+.5f}, {g['second']['high']:+.5f}] | "
                      f"[{g['bootstrap']['second'][0]:+.5f}, {g['bootstrap']['second'][1]:+.5f}] |",
                      f"| G | {g['estimate']:+.5f} | [{g['low']:+.5f}, {g['high']:+.5f}] | "
                      f"[{g['bootstrap']['low']:+.5f}, {g['bootstrap']['high']:+.5f}] |", "",
                      f"读法：{READING_ZH[g['reading']]}；相对静默的工程判断（δ_J）：{engineering[g['engineering']]}。", ""]
        if "S48" in out:
            ref = out["S48"]
            gs = ref["G"]
            lines += [f"补足静默至 48 条（{ref['arm']}），S48 − Q† 为 {_fmt(gs['first'])}，"
                      f"G = {gs['estimate']:+.5f} [{gs['low']:+.5f}, {gs['high']:+.5f}]，"
                      f"{READING_ZH[gs['reading']]}。", ""]
        if "secondary" in out:
            lines += ["| 中间预算 | S − Q_p（99.375%） | Q₁ − Q_p（99.375%） | G_p 界 | 读法 |", "| --- | --- | --- | --- | --- |"]
            for b in s5.INTERMEDIATE:
                entry = out["secondary"]["per_budget"][b]
                lines.append(f"| {b} | {_fmt(entry['S - Qp'])} | {_fmt(entry['Q1 - Qp'])} | "
                             f"[{entry['low']:+.5f}, {entry['high']:+.5f}] | {READING_ZH[entry['reading']]} |")
            overall = {"every intermediate budget excluded": "所有测试点均排除严格改善",
                       "at least one intermediate budget improves": "至少一个测试点同时改善", "undecided": "未决"}
            lines += ["", f"次要检验总体判断为{overall[out['secondary']['overall']]}。", ""]
        lines += [f"全频相对静默：S − Q₁ = {_fmt(out['full_vs_silent'])}（95%）。", "",
                  "| 预算 | S − Q | S − N | N − M | M − Q | 资源 S − R | M ≡ Q | R ≡ IQ ≡ IN |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for b in out["budgets"]:
            e = out["per_budget"][b]
            ident = e["identity_M_Q"]
            m_q = f"适用，{ident['identical']}" if ident["applies"] else f"不适用，{ident['identical']} 相同"
            r_id = (f"{e['identity_R']['IQ']}/{e['identity_R']['IN']}" if "identity_R" in e else "—")
            lines.append(f"| {b} | {_fmt(e['S - Q'])} | {_fmt(e['S - N'])} | {_fmt(e['N - M'])} | {_fmt(e['M - Q'])} | "
                         f"{_fmt(e['S - R'])} | {m_q} | {r_id} |")
        lines += ["", "空口按计分窗截取。登记、物理送达（含屏蔽）、等待及交付时延覆盖含预热的全回合。", "",
                  "| 臂 | 空口 µs/回合 | 空口份额 | 登记/回合 | 物理送达/回合 | 送达率 | 平均等待 µs | 平均送达时延 µs |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm in ["S"] + [kind + b for b in out["budgets"] for kind in ("Q", "N", "M", "R", "PQ")
                            if kind + b in out["feedback"]]:
            f = out["feedback"][arm]
            if "opened" in f:
                lines.append(f"| {arm} | {f['airtime_us']:.0f} | {f['airtime_share']:.4f} | {f['opened']:.1f} | "
                             f"{f['delivered'] + f['masked']:.1f} | {f['delivery_rate']:.4f} | {f['mean_wait_us']:.0f} | "
                             f"{f['mean_delivery_us']:.0f} |")
            else:
                lines.append(f"| {arm} | {f['airtime_us']:.0f} | {f['airtime_share']:.4f} | — | — | — | — | — |")
        rows = [(b, out["per_budget"][b]) for b in out["budgets"] if "periodic" in out["per_budget"][b]]
        if rows:
            lines += ["", "| 预算 | 周期：S − PQ | PQ − Q（周期相对伯努利） | 周期资源 S − PR |", "| --- | --- | --- | --- |"]
            for b, e in rows:
                lines.append(f"| {b} | {_fmt(e['periodic']['S - PQ'])} | {_fmt(e['periodic']['PQ - Q'])} | "
                             f"{_fmt(e['periodic']['S - PR'])} |")
        if "S48" in out:
            lines += ["", "配平消融采用每侧 7 条共享规则和等量本格规则。未配平结果保留在 JSON 的 original_ablation。"]
        lines += ["", "| 预算 / 格 | 新方法最优 | 旧方法最优 | J(新) − J(旧)（95%） |", "| --- | --- | --- | --- |"]
        for b in out["budgets"]:
            e = out["per_budget"][b]
            for kind, a in e["ablation"].items():
                text = "同一规则" if a["new - old"] is None else _fmt(a["new - old"])
                lines.append(f"| {b} {kind} | {a['new']} | {a['old']} | {text} |")
        lines.append("")
    for role, m in results.get("mechanism", {}).items():
        lines += [f"## 机制 {role}（固定规则：{m['rule']}）", "", "| 预算 | F 正常 | F 屏蔽 | F 常量 |",
                  "| --- | --- | --- | --- |"]
        for b in s5.BUDGETS:
            lines.append(f"| {b} | {_fmt(m['curve']['normal'][b])} | {_fmt(m['curve']['mask'][b])} | "
                         f"{_fmt(m['curve']['constant'][b])} |")
        z = m["consistency"]["z"]
        z_text = "未定义" if z is None else f"{z:.2f}"
        lines += ["", f"F(0) − F(1) = {_fmt(m['whole_change'])}；样本积分 E[n(J⁰ − J¹)] = {_fmt(m['integral']['D'])}；"
                      f"差 {m['consistency']['integral - whole']:+.5f}（z = {z_text}）。", "",
                  "| 项（n 倍，样本均值） | 估计 [95%] |", "| --- | --- |"]
        for k in ("D", "occupancy", "refresh", "content"):
            lines.append(f"| {k} | {_fmt(m['integral'][k])} |")
        lines += ["", f"样本 {m['samples']['count']} 个；J⁰ = J¹ 的 {m['samples']['zero_D']} 个；三项全零 "
                      f"{m['samples']['zero_all']} 个；逐样本分解残差最大 {m['samples']['residual']:.1e}。", ""]
        lines += ["| p 范围（左闭右开） | 回合 | 总边际 | 占用 | 刷新 | 内容 |",
                  "| --- | ---: | --- | --- | --- | --- |"]
        for group, terms in m["derivative_bins"].items():
            parts = " | ".join(_fmt(terms[k]) for k in ("D", "occupancy", "refresh", "content"))
            lines.append(f"| {group} | {terms['D']['n']} | {parts} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def net_gain_figure(results: dict) -> str:
    panels = []
    for role, out in results["roles"].items():
        series = []
        for index, (kind, label) in enumerate((("Q", "量化 Q_p"), ("N", "空广播 N_p"))):
            points = [{"x": 0.0, "y": 0.0, "tip": "静默 S"}]
            for b in out["budgets"]:
                e = out["per_budget"][b]
                entry = e["S - Q"] if kind == "Q" else e["S - N"]
                points.append({"x": s5.p_value(b), "y": entry["mean"], "emphasis": b == results["p_dagger"] and kind == "Q",
                               "label": "p†" if b == results["p_dagger"] and kind == "Q" else "",
                               "tip": f"{label} p = {b}：J(S) − J = {_fmt(entry)}"})
            series.append({"series": index, "line": True, "points": points})
        panels.append({"title": f"{role}：相对静默的净收益", "x_label": "发送概率 p", "y_label": "J(S) − J（正值有利）",
                       "series": series})
        airtime = [{"x": 0.0, "y": 0.0, "tip": "静默"}] + [
            {"x": s5.p_value(b), "y": out["feedback"][f"Q{b}"]["airtime_share"],
             "tip": f"Q p = {b}：空口份额 {out['feedback'][f'Q{b}']['airtime_share']:.4f}"} for b in out["budgets"]]
        panels.append({"title": f"{role}：实际反馈空口份额", "x_label": "发送概率 p", "y_label": "计分窗内份额",
                       "series": [{"series": 0, "line": True, "points": airtime}]})
    return svgplot.xy_panels(panels, title="稀疏反馈预算：净收益与实际空口",
                             subtitle="每点为各预算独立校准的规则在留出回合上的均值；相同 p 不等于相同服务",
                             legend=[(0, "量化 Q_p"), (1, "空广播 N_p")], columns=2)


def decomposition_figure(results: dict) -> str:
    panels = []
    for role, out in results["roles"].items():
        rows = []
        for b in out["budgets"]:
            e = out["per_budget"][b]
            for index, (key, label) in enumerate((("S - R", "资源 S − R"), ("S - N", "S − N"), ("N - M", "N − M"),
                                                   ("M - Q", "M − Q"))):
                rows.append({"label": f"p = {b} {label}", "series": index,
                             **{k: e[key][k] for k in ("mean", "low", "high")}})
        panels.append({"title": role, "rows": rows})
    return svgplot.interval_panels(panels, title="各预算的分解（95%）", subtitle="正值有利于减号后的臂",
                                   x_label="J 的配对差", columns=2)


def age_figure(results: dict) -> str:
    out = results["roles"]["x4"]
    pd = results["p_dagger"]
    edges = ["<1.1", "1.1–2", "2–5", "5–10", "10–20", "20–40", "≥40", "无消息"]
    panels = []
    for arm in (f"Q{pd}", "Q1"):
        f = out["feedback"][arm]
        total = sum(f["ages"].values())
        rows = []
        for index, label in enumerate(edges):
            key = "none" if index == 7 else str(index)
            support, changes = f["ages"].get(key, 0), f["changed"].get(key, 0)
            if not support:
                continue
            for i, (term, value) in enumerate((("占比", support / total), ("改变率", changes / support))):
                if i and key == "none":
                    continue
                axis = label if key == "none" else label + " ms"
                rows.append({"label": f"{axis} {term} {value:.2%}", "series": i, "mean": value,
                             "low": value, "high": value, "tip": f"{changes} / {support}，总决定 {total}"})
        panels.append({"title": f"{arm}，共 {total} 次决定", "rows": rows})
    return svgplot.interval_panels(panels, title="×4 计分期的消息年龄与动作变化",
                                   subtitle="占比按全部决定计算。改变率为该段内移除最近消息会改变动作的比例，悬停查看计数。",
                                   legend=[(0, "占比    "), (1, "改变率")], x_label="比例", columns=2)


def marginal_figure(results: dict) -> str:
    panels = []
    for role, m in results["mechanism"].items():
        rows = []
        for group, terms in [("全区间", m["integral"]), *m["derivative_bins"].items()]:
            for i, (key, label) in enumerate((("D", "合计"), ("occupancy", "占用"), ("refresh", "刷新"),
                                              ("content", "内容"))):
                rows.append({"label": f"{group}  {label}", "series": i,
                             **{k: terms[key][k] for k in ("mean", "low", "high")}})
        panels.append({"title": role, "rows": rows})
    return svgplot.interval_panels(panels, title="单次发送的边际价值分解",
                                   subtitle="每回合随机抽一个机会，乘机会总数。横线为描述性 95% 区间，正值表示降低损失。",
                                   x_label="按 p 分段的平均边际价值", columns=2)


def mechanism_figure(results: dict) -> str:
    panels = []
    for role, m in results.get("mechanism", {}).items():
        series = []
        for index, (mode, label) in enumerate((("normal", "正常"), ("mask", "全部屏蔽"), ("constant", "全部常量"))):
            series.append({"series": index, "line": True,
                           "points": [{"x": s5.p_value(b), "y": m["curve"][mode][b]["mean"],
                                       "tip": f"{label} p = {b}：{_fmt(m['curve'][mode][b])}"} for b in s5.BUDGETS]})
        panels.append({"title": f"{role}：固定规则 R* 的 F(p)", "x_label": "发送概率 p", "y_label": "平均 J",
                       "series": series})
    return svgplot.xy_panels(panels, title="固定规则的预算曲线", subtitle="同一组回合配对；正常、全部屏蔽与全部替为常量",
                             legend=[(0, "正常"), (1, "全部屏蔽"), (2, "全部常量")], columns=2)


# --- commands ---------------------------------------------------------------------------------------------------------


def load_all(protocol_path: Path, heldout_dir: Path, mechanism_dir: Path | None, *, rehearsal=False) -> tuple[dict, str, dict, dict | None]:
    protocol = read_json(protocol_path)
    sha = sha256_file(protocol_path)
    if not rehearsal and (sha != sha256_file(r5.PROTOCOL_PATH) or "balance" not in protocol):
        raise IntegrityError("different protocol from the repository freeze")
    if protocol["inputs"]["run_sha256"] != s5.run_digest():
        raise IntegrityError("simulation code differs from the freeze")
    check_inputs(protocol)
    first, last = protocol["heldout"]["episodes"]
    heldout = load_bundle(heldout_dir, "heldout", protocol, sha, heldout_plan(protocol),
                          {"namespace": protocol["heldout"]["namespace"], "episodes": [first, last]})
    mechanism = None
    if mechanism_dir is not None and protocol["mechanism"]["rule"]["method"] is not None:
        mechanism = {}
        for role in sorted(protocol["conditions"]):
            curve_plan, world_plan, plan = mechanism_plans(protocol, role)
            saved = read_json(mechanism_dir / f"plan-{role}.json")
            if digest(saved) != digest({"protocol_sha256": sha, "samples": plan}):
                raise IntegrityError(f"{role}: sampling plan differs from the frozen draws")
            scope = {"namespace": protocol["mechanism"]["namespace"], "role": role}
            curve = load_bundle(mechanism_dir, f"curve-{role}", protocol, sha, curve_plan, scope)
            worlds = load_bundle(mechanism_dir, f"worlds-{role}", protocol, sha, world_plan, scope)
            mechanism[role] = (curve, worlds, plan, role)
    return protocol, sha, heldout, mechanism


def command_analyze(args: argparse.Namespace) -> int:
    try:
        protocol, sha, heldout, mechanism = load_all(Path(args.protocol), Path(args.heldout), Path(args.mechanism))
        results = analyze(protocol, sha, heldout, mechanism)
    except (ValueError, KeyError, TypeError, OSError, EOFError, IndexError) as error:
        print(f"analysis stopped: {error}")
        return 2
    results["inputs"] = {"protocol": str(Path(args.protocol)).replace("\\", "/"), "protocol_sha256": sha}
    write_json(Path(args.out), results)
    for role, out in results["roles"].items():
        if "G" in out:
            g = out["G"]
            print(f"{role}: G {g['estimate']:+.5f} in [{g['low']:+.5f}, {g['high']:+.5f}]: {g['reading']}")
    print(f"-> {args.out}")
    return 0


def command_tables(args: argparse.Namespace) -> int:
    protocol, sha = read_json(Path(args.protocol)), sha256_file(Path(args.protocol))
    results = read_json(Path(args.results))
    if results["protocol_sha256"] != sha:
        print("tables stopped: the results are not of this protocol")
        return 2
    Path(args.out).write_text(render_tables(protocol, results), encoding="utf-8", newline="\n")
    print(f"tables -> {args.out}")
    return 0


def command_figures(args: argparse.Namespace) -> int:
    sha = sha256_file(Path(args.protocol))
    results = read_json(Path(args.results))
    if results["protocol_sha256"] != sha:
        print("figures stopped: the results are not of this protocol")
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    documents = {"study005_net_gain.svg": net_gain_figure(results),
                 "study005_decomposition.svg": decomposition_figure(results),
                 "study005_ages.svg": age_figure(results)}
    if results.get("mechanism"):
        documents["study005_mechanism.svg"] = mechanism_figure(results)
        documents["study005_marginal.svg"] = marginal_figure(results)
    for name, text in documents.items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"figures {sorted(documents)} -> {out}")
    return 0


def command_replay(args: argparse.Namespace) -> int:
    """Rerun whole held-out episodes of the main arms from scenario generation and compare with the records; by default
    the first episodes and the one closest to overturning the primary reading."""
    protocol, sha, heldout, mechanism = load_all(Path(args.protocol), Path(args.heldout), Path(args.mechanism))
    results = read_json(Path(args.results))
    if results["protocol_sha256"] != sha or protocol["inputs"]["run_sha256"] != s5.run_digest():
        raise IntegrityError("replay inputs differ from the frozen protocol")
    pd = protocol["p_dagger"]
    episodes = list(range(protocol["heldout"]["episodes"][0], protocol["heldout"]["episodes"][0] + args.episodes))
    primary = results["roles"]["x4"]
    key = "least_favourable" if primary["G"]["reading"] == "supported" else "most_favourable"
    closest = primary["closest"][key]["episode"]
    episodes = sorted(set(episodes + [closest]))
    arms = [a for a in (f"x4/S", f"x4/Q{pd}", "x4/Q1", f"x4/N{pd}", f"x4/M{pd}", f"x4/R{pd}") if a in protocol["arms"]]
    profile = s3.load_profile(s5.PROFILE_PATH)
    compared, same, rows = 0, 0, []
    for arm in arms:
        spec = protocol["arms"][arm]
        c = protocol["conditions"][spec["role"]]
        config = config_from_dict(c["config"])
        for e in episodes:
            scenario = make_scenario(config, protocol["heldout"]["namespace"], c["name"], e)
            result = run_episode(config, scenario, method_from_dict(spec["method"]), profile, diagnose=spec["detailed"],
                                 feedback_log=spec["method"]["feedback"] != "silent")
            record = heldout[arm][e]
            ok = (result.cost == record["cost"] and list(result.group_costs) == record["group_costs"]
                  and result.counts == record["counts"] and result.ledger == record["ledger"]
                  and result.metrics == record["metrics"] and result.feedback_log == record["feedback_log"]
                  and digest(result.diagnostics) == digest(record["diagnostics"]))
            compared += 1
            same += ok
            rows.append({"arm": arm, "episode": e, "cost": result.cost, "identical": ok})
    document = {"protocol_sha256": sha, "episodes": episodes, "closest_episode": closest, "arms": arms,
                "compared": compared, "identical": same, "rows": rows, "run_sha256": s5.run_digest()}
    if mechanism:
        document["post_hoc_extremes"] = replay_extremes(protocol, mechanism["x4"], profile)
    write_json(Path(args.out), document)
    print(f"replayed {compared} runs of episodes {episodes} (closest {closest}): {same} identical -> {args.out}")
    return 0 if same == compared else 1


def replay_extremes(protocol, bundle, profile):
    """Explain both tails without selecting on the direction of the estimated mean."""
    _, worlds, plan, role = bundle
    condition = protocol["conditions"][role]
    config = config_from_dict(condition["config"])
    namespace = protocol["mechanism"]["namespace"]
    rule = protocol["mechanism"]["rule"]["method"]

    def effect(sample):
        e = sample["episode"]
        return worlds["world/off"][e]["cost"] - worlds["world/on"][e]["cost"]

    output = []
    for sample in (min(plan, key=effect), max(plan, key=effect)):
        e, group, tick = sample["episode"], sample["group"], sample["tick"]
        scenario = make_scenario(config, namespace, condition["name"], e)
        runs = {}
        for task in r5.world_tasks(rule, condition, namespace, [sample], role):
            arm = task["key"][0]
            result = run_episode(config, scenario, method_from_dict(task["method"]), profile, trace=True,
                                 record=True, opportunity=task["opportunity"])
            saved = worlds[arm][e]
            if saved["cost"] != result.cost or saved["ledger"] != result.ledger:
                raise IntegrityError(f"{role} {arm} {e}: four-world replay differs")
            after = [d for d in result.decisions if d["group"] == group and d["tick"] >= tick and not d["skipped"]]
            frames = [f for f in result.trace["frames"] if f["id"] == f"fb{group}.{tick}"]
            runs[arm] = {"cost": result.cost, "transmission": frames,
                         "progressive_from_tick": sum(d["action"] == "progressive" for d in after),
                         "first_decisions": [[d["tick"], d["action"], d["view"]["feedback"]] for d in after[:2]]}
        output.append({"sample": sample, "off_minus_on": effect(sample), "runs": runs})
    return output


def command_dry_run(args: argparse.Namespace) -> int:
    """Rehearse the held-out and mechanism stages on spare episodes with an uncommitted protocol."""
    selects = r5.load_selects()
    frequency, pilot = read_json(s5.FREQUENCY_PATH), lp.read_gz(r5.PILOT_PATH)
    protocol = (r5.load_protocol(True)[0] if r5.PROTOCOL_PATH.exists() else
                r5.build_protocol(selects, frequency, pilot, commit=s3.git("rev-parse", "HEAD")))
    protocol["heldout"] = {**protocol["heldout"], "namespace": s5.NAMESPACES["dry_run"], "episodes": [0, args.episodes]}
    protocol["mechanism"] = {**protocol["mechanism"], "namespace": s5.NAMESPACES["dry_run"] + "-mechanism",
                             "curve": {"x4": [0, args.episodes], "x8": [0, args.episodes]},
                             "samples": {**protocol["mechanism"]["samples"], "x4": 2 * args.episodes,
                                         "x8": args.episodes, "first_episode": 0}}
    out = Path(args.out)
    path = out / "protocol.json"
    if path.resolve() == r5.PROTOCOL_PATH.resolve():
        raise IntegrityError("dry run may not overwrite the freeze")
    write_json(path, protocol)
    sha = sha256_file(path)
    first, last = protocol["heldout"]["episodes"]
    chunks = [list(range(first, last))]
    results = r5.run_chunked(lambda part: r5.arm_tasks(protocol["arms"], protocol["conditions"],
                                                       protocol["heldout"]["namespace"], part), chunks, "dryrun", sha,
                             args.workers, s5.RUNS_DIR / "dryrun_chunks")
    r5.write_records(results, protocol, sha, "heldout", out, {"namespace": protocol["heldout"]["namespace"],
                                                             "episodes": [first, last]})
    mech = protocol["mechanism"]
    rule = mech["rule"]["method"]
    if rule is not None:
        for role in sorted(protocol["conditions"]):
            c = protocol["conditions"][role]
            curve = r5.run_chunked(lambda part: r5.curve_tasks(rule, c, mech["namespace"], part, role),
                                   [list(range(*mech["curve"][role]))], f"dry-curve-{role}", sha, args.workers,
                                   s5.RUNS_DIR / "dryrun_chunks")
            plan = r5.sample_plan(c, mech["namespace"], mech["samples"][role], 0)
            worlds = r5.run_chunked(lambda part: r5.world_tasks(rule, c, mech["namespace"], part, role), [plan],
                                    f"dry-worlds-{role}", sha, args.workers, s5.RUNS_DIR / "dryrun_chunks")
            scope = {"namespace": mech["namespace"], "role": role}
            r5.write_records(curve, protocol, sha, f"curve-{role}", out, scope)
            r5.write_records(worlds, protocol, sha, f"worlds-{role}", out, scope)
            write_json(out / f"plan-{role}.json", {"protocol_sha256": sha, "samples": plan})
    _, _, heldout, mechanism = load_all(path, out, out, rehearsal=True)
    results = analyze(protocol, sha, heldout, mechanism)
    write_json(out / "results.json", results)
    (out / "tables.md").write_text(render_tables(protocol, results), encoding="utf-8", newline="\n")
    print(f"dry run: {len(protocol['arms'])} arms x {args.episodes} episodes -> {out}")
    return 0


def command_worked_example(args: argparse.Namespace) -> int:
    write_json(Path(args.out), marginal.report())
    print(f"worked example -> {args.out}")
    return 0


def register(commands) -> None:
    defaults = {"protocol": str(r5.PROTOCOL_PATH), "heldout": str(r5.HELDOUT_DIR), "mechanism": str(r5.MECHANISM_DIR)}
    parser = commands.add_parser("analyze", help="G, its parts and the mechanism from the committed records")
    for k, v in defaults.items():
        parser.add_argument(f"--{k}", default=v)
    parser.add_argument("--out", default=str(RESULTS_PATH))
    parser.set_defaults(run=command_analyze)
    for name, handler, out in (("tables", command_tables, TABLES_PATH), ("figures", command_figures, FIGURES_DIR)):
        parser = commands.add_parser(name, help=f"the report's {name} from the results")
        parser.add_argument("--protocol", default=defaults["protocol"])
        parser.add_argument("--results", default=str(RESULTS_PATH))
        parser.add_argument("--out", default=str(out))
        parser.set_defaults(run=handler)
    parser = commands.add_parser("replay", help="rerun whole held-out episodes of the main arms and compare")
    parser.add_argument("--protocol", default=defaults["protocol"])
    parser.add_argument("--heldout", default=defaults["heldout"])
    parser.add_argument("--mechanism", default=defaults["mechanism"])
    parser.add_argument("--results", default=str(RESULTS_PATH))
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--out", default=str(REPLAY_PATH))
    parser.set_defaults(run=command_replay)
    parser = commands.add_parser("dry-run", help="rehearse the held-out and mechanism stages on spare episodes")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--out", default=str(DRYRUN_DIR))
    parser.set_defaults(run=command_dry_run)
    parser = commands.add_parser("worked-example", help="the exact finite example of decision 0007")
    parser.add_argument("--out", default=str(s5.STUDY_DIR / "worked_example.json"))
    parser.set_defaults(run=command_worked_example)
