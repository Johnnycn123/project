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
import math
import random
from fractions import Fraction
from pathlib import Path

from . import ladder_profile as lp
from . import marginal
from . import stats, svgplot
from . import study3 as s3
from . import study5 as s5
from . import study5_run as r5
from .calibration import derive_seed
from .fleet import make_scenario, run_episode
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


def load_bundle(directory: Path, label: str, protocol: dict, protocol_sha: str, planned: dict, scope: dict) -> dict:
    """``planned`` maps role -> arm -> {"episodes": [...], "methods": {episode: method digest}}."""
    manifest_path = directory / f"{label}-manifest.json"
    if not manifest_path.is_file():
        raise IntegrityError(f"no manifest {manifest_path}")
    manifest = read_json(manifest_path)
    if manifest.get("protocol_sha256") != protocol_sha or manifest.get("run_sha256") != protocol["inputs"]["run_sha256"]:
        raise IntegrityError(f"{label}: the runs are not of this protocol and code")
    expected_runs = sum(len(a["episodes"]) for arms in planned.values() for a in arms.values())
    if (manifest.get("label") != label or any(manifest.get(k) != v for k, v in scope.items())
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
        if set(document["arms"]) != set(arms):
            raise IntegrityError(f"{label}: {path} holds arms outside or missing from the plan")
        mine = {}
        for arm, plan in arms.items():
            records = document["arms"][arm]
            if [r["episode"] for r in records] != sorted(plan["episodes"]):
                raise IntegrityError(f"{label}: {arm} has episodes other than the planned ones")
            for r in records:
                if r.get("method_sha256") != plan["methods"][r["episode"]]:
                    raise IntegrityError(f"{label}: {arm} episode {r['episode']} ran another method")
                cost = r.get("cost")
                if r.get("status") != "ok" or not isinstance(cost, (int, float)) or not math.isfinite(cost):
                    raise IntegrityError(f"{label}: {arm} episode {r['episode']} failed or has a non-finite cost")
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
        planned.setdefault(spec["role"], {})[arm] = {"episodes": episodes, "methods": {e: method for e in episodes}}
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
        curve[arm] = {"episodes": curve_episodes, "methods": {e: digest(task["method"]) for e in curve_episodes}}
    plan = r5.sample_plan(c, mech["namespace"], mech["samples"][role], mech["samples"]["first_episode"])
    worlds: dict = {f"world/{w}": {"episodes": [s["episode"] for s in plan], "methods": {}} for w in
                    ("off", "on", "mask", "constant")}
    for task in r5.world_tasks(rule, c, mech["namespace"], plan, role):
        worlds[task["key"][0]]["methods"][task["key"][1]] = digest(task["method"])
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
            entry["ablation"] = ablation
            out["per_budget"][b] = entry
            for kind in ("Q", "N", "M", "R"):
                out["feedback"][f"{kind}{b}"] = feedback_summary(records[f"{role}/{kind}{b}"], c["config"])
            if f"{role}/PQ{b}" in arms:
                out["feedback"][f"PQ{b}"] = feedback_summary(records[f"{role}/PQ{b}"], c["config"])
        out["means"] = {arm: ordered_sum(cost(arm)) / len(episodes) for arm in sorted(arms)}
        results["roles"][role] = out
    return results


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
    est, direct = out["integral"]["D"], out["whole_change"]
    se = math.sqrt((est["sd"] / math.sqrt(est["n"])) ** 2 + (direct["sd"] / math.sqrt(direct["n"])) ** 2)
    out["consistency"] = {"integral - whole": est["mean"] - direct["mean"], "se": se,
                          "z": (est["mean"] - direct["mean"]) / se if se else None}
    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    out["derivative_bins"] = {}
    for lo, hi in bins:
        mine = [r for r in rows if lo <= r["p"] < hi]
        if len(mine) > 1:
            out["derivative_bins"][f"{lo:.1f}-{hi:.1f}"] = {k: interval([r["n"] * r[k] for r in mine], 0.95)
                                                           for k in ("D", "occupancy", "refresh", "content")}
    grid = [s5.p_value(b) for b in s5.BUDGETS]
    means = [out["curve"]["normal"][b]["mean"] for b in s5.BUDGETS]
    trapezoid = ordered_sum((grid[i + 1] - grid[i]) * (means[i] - means[i + 1]) for i in range(len(grid) - 1))
    out["trapezoid_check"] = {"sum of curve steps": trapezoid, "whole_change": direct["mean"]}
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
            lines += ["| 量 | 估计 | 区间（各 97.5%，联合 95%） | 自助 |", "| --- | --- | --- | --- |",
                      f"| E[J(S) − J(Q†)] | {g['first']['mean']:+.5f} | [{g['first']['low']:+.5f}, {g['first']['high']:+.5f}] | "
                      f"[{g['bootstrap']['first'][0]:+.5f}, {g['bootstrap']['first'][1]:+.5f}] |",
                      f"| E[J(Q₁) − J(Q†)] | {g['second']['mean']:+.5f} | [{g['second']['low']:+.5f}, {g['second']['high']:+.5f}] | "
                      f"[{g['bootstrap']['second'][0]:+.5f}, {g['bootstrap']['second'][1]:+.5f}] |",
                      f"| G | {g['estimate']:+.5f} | [{g['low']:+.5f}, {g['high']:+.5f}] | "
                      f"[{g['bootstrap']['low']:+.5f}, {g['bootstrap']['high']:+.5f}] |", "",
                      f"读法：{READING_ZH[g['reading']]}；工程判断（相对静默对 δ_J）：{g['engineering']}。", ""]
        if "secondary" in out:
            lines += ["| 中间预算 | S − Q_p（99.375%） | Q₁ − Q_p（99.375%） | G_p 界 | 读法 |", "| --- | --- | --- | --- | --- |"]
            for b, entry in out["secondary"]["per_budget"].items():
                lines.append(f"| {b} | {_fmt(entry['S - Qp'])} | {_fmt(entry['Q1 - Qp'])} | "
                             f"[{entry['low']:+.5f}, {entry['high']:+.5f}] | {READING_ZH[entry['reading']]} |")
            lines += ["", f"次要检验的总体：{out['secondary']['overall']}。", ""]
        lines += [f"全频相对静默：S − Q₁ = {_fmt(out['full_vs_silent'])}（95%）。", "",
                  "| 预算 | S − Q | S − N | N − M | M − Q | 资源 S − R | M ≡ Q | R ≡ IQ ≡ IN |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for b, e in out["per_budget"].items():
            ident = e["identity_M_Q"]
            m_q = f"适用，{ident['identical']}" if ident["applies"] else f"不适用，{ident['identical']} 相同"
            r_id = (f"{e['identity_R']['IQ']}/{e['identity_R']['IN']}" if "identity_R" in e else "—")
            lines.append(f"| {b} | {_fmt(e['S - Q'])} | {_fmt(e['S - N'])} | {_fmt(e['N - M'])} | {_fmt(e['M - Q'])} | "
                         f"{_fmt(e['S - R'])} | {m_q} | {r_id} |")
        lines += ["", "| 臂 | 空口 µs/回合 | 空口份额 | 开启/回合 | 送达/回合 | 送达率 | 平均等待 µs | 平均送达时延 µs |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm, f in out["feedback"].items():
            if "opened" in f:
                lines.append(f"| {arm} | {f['airtime_us']:.0f} | {f['airtime_share']:.4f} | {f['opened']:.1f} | "
                             f"{f['delivered']:.1f} | {f['delivery_rate']:.4f} | {f['mean_wait_us']:.0f} | "
                             f"{f['mean_delivery_us']:.0f} |")
            else:
                lines.append(f"| {arm} | {f['airtime_us']:.0f} | {f['airtime_share']:.4f} | — | — | — | — | — |")
        rows = [(b, e) for b, e in out["per_budget"].items() if "periodic" in e]
        if rows:
            lines += ["", "| 预算 | 周期：S − PQ | PQ − Q（周期相对伯努利） | 周期资源 S − PR |", "| --- | --- | --- | --- |"]
            for b, e in rows:
                lines.append(f"| {b} | {_fmt(e['periodic']['S - PQ'])} | {_fmt(e['periodic']['PQ - Q'])} | "
                             f"{_fmt(e['periodic']['S - PR'])} |")
        lines += ["", "| 预算 / 格 | 新方法最优 | 旧方法最优 | J(新) − J(旧)（95%） |", "| --- | --- | --- | --- |"]
        for b, e in out["per_budget"].items():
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
        lines += ["", f"F(0) − F(1) = {_fmt(m['whole_change'])}；样本积分 E[n(J⁰ − J¹)] = {_fmt(m['integral']['D'])}；"
                      f"差 {m['consistency']['integral - whole']:+.5f}（z = {m['consistency']['z']:.2f}）。", "",
                  "| 项（n 倍，样本均值） | 估计 [95%] |", "| --- | --- |"]
        for k in ("D", "occupancy", "refresh", "content"):
            lines.append(f"| {k} | {_fmt(m['integral'][k])} |")
        lines += ["", f"样本 {m['samples']['count']} 个；J⁰ = J¹ 的 {m['samples']['zero_D']} 个；三项全零 "
                      f"{m['samples']['zero_all']} 个；逐样本分解残差最大 {m['samples']['residual']:.1e}。", ""]
    return "\n".join(lines) + "\n"


def net_gain_figure(results: dict) -> str:
    panels = []
    for role, out in results["roles"].items():
        series = []
        for index, (kind, label) in enumerate((("Q", "量化 Q_p"), ("N", "空广播 N_p"))):
            points = [{"x": 0.0, "y": 0.0, "tip": "静默 S"}]
            for b, e in out["per_budget"].items():
                entry = e["S - Q"] if kind == "Q" else e["S - N"]
                points.append({"x": s5.p_value(b), "y": entry["mean"], "emphasis": b == results["p_dagger"] and kind == "Q",
                               "label": "p†" if b == results["p_dagger"] and kind == "Q" else "",
                               "tip": f"{label} p = {b}：J(S) − J = {_fmt(entry)}"})
            series.append({"series": index, "line": True, "points": points})
        panels.append({"title": f"{role}：相对静默的净收益", "x_label": "发送概率 p", "y_label": "J(S) − J（正值有利）",
                       "series": series})
        airtime = [{"x": 0.0, "y": 0.0, "tip": "静默"}] + [
            {"x": s5.p_value(b), "y": out["feedback"][f"Q{b}"]["airtime_share"],
             "tip": f"Q p = {b}：空口份额 {out['feedback'][f'Q{b}']['airtime_share']:.4f}"} for b in out["per_budget"]]
        panels.append({"title": f"{role}：实际反馈空口份额", "x_label": "发送概率 p", "y_label": "计分窗内份额",
                       "series": [{"series": 0, "line": True, "points": airtime}]})
    return svgplot.xy_panels(panels, title="稀疏反馈预算：净收益与实际空口",
                             subtitle="每点为各预算独立校准的规则在留出回合上的均值；相同 p 不等于相同服务",
                             legend=[(0, "量化 Q_p"), (1, "空广播 N_p")], columns=2)


def decomposition_figure(results: dict) -> str:
    panels = []
    for role, out in results["roles"].items():
        rows = []
        for b, e in out["per_budget"].items():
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
    edges = ["<1.1", "1.1–2", "2–5", "5–10", "10–20", "20–40", "≥40"]
    rows = []
    for arm in (f"Q{pd}", "Q1"):
        f = out["feedback"][arm]
        total = sum(f["ages"].values()) or 1
        shares = [f["ages"].get(str(i), 0) / total for i in range(len(edges))] + [f["ages"].get("none", 0) / total]
        rows.append({"label": f"{arm} 决定的消息年龄", "values": shares,
                     "tips": [f"{arm}：{name} ms {s:.1%}" for name, s in zip(edges + ["无消息"], shares)]})
        changed = [f["changed"].get(str(i), 0) / max(f["ages"].get(str(i), 0), 1) for i in range(len(edges))]
        rows.append({"label": f"{arm} 消息改变决定的份额", "values": [c / max(len(edges), 1) for c in changed] + [0.0],
                     "tips": [f"{arm}：{name} ms 中 {c:.1%} 的决定因消息而改变" for name, c in zip(edges, changed)]})
    return svgplot.stacked_bars(rows, title="主工况按消息年龄的支持量与决策变化",
                                subtitle="上行：计分期决定按最近消息年龄的分布；下行：各年龄段中被消息改变的份额（按段数缩放）",
                                categories=[(i % 8, name) for i, name in enumerate(edges + ["无消息"])],
                                x_label="份额")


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


def load_all(protocol_path: Path, heldout_dir: Path, mechanism_dir: Path) -> tuple[dict, str, dict, dict | None]:
    protocol = read_json(protocol_path)
    sha = sha256_file(protocol_path)
    check_inputs(protocol)
    first, last = protocol["heldout"]["episodes"]
    heldout = load_bundle(heldout_dir, "heldout", protocol, sha, heldout_plan(protocol),
                          {"namespace": protocol["heldout"]["namespace"], "episodes": [first, last]})
    mechanism = None
    if protocol["mechanism"]["rule"]["method"] is not None and (mechanism_dir / "curve-x4-manifest.json").exists():
        mechanism = {}
        for role in sorted(protocol["conditions"]):
            curve_plan, world_plan, plan = mechanism_plans(protocol, role)
            scope = {"namespace": protocol["mechanism"]["namespace"], "role": role}
            curve = load_bundle(mechanism_dir, f"curve-{role}", protocol, sha, curve_plan, scope)
            worlds = load_bundle(mechanism_dir, f"worlds-{role}", protocol, sha, world_plan, scope)
            mechanism[role] = (curve, worlds, plan, role)
    return protocol, sha, heldout, mechanism


def command_analyze(args: argparse.Namespace) -> int:
    try:
        protocol, sha, heldout, mechanism = load_all(Path(args.protocol), Path(args.heldout), Path(args.mechanism))
        results = analyze(protocol, sha, heldout, mechanism)
    except (IntegrityError, KeyError) as error:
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
    for name, text in documents.items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"figures {sorted(documents)} -> {out}")
    return 0


def command_replay(args: argparse.Namespace) -> int:
    """Rerun whole held-out episodes of the main arms from scenario generation and compare with the records; by default
    the first episodes and the one closest to overturning the primary reading."""
    protocol, sha, heldout, _ = load_all(Path(args.protocol), Path(args.heldout), Path("nonexistent"))
    results = read_json(Path(args.results))
    pd = protocol["p_dagger"]
    episodes = list(range(protocol["heldout"]["episodes"][0], protocol["heldout"]["episodes"][0] + args.episodes))
    closest = results["roles"]["x4"]["closest"]["most_favourable"]["episode"]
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
                  and result.metrics == record["metrics"])
            compared += 1
            same += ok
            rows.append({"arm": arm, "episode": e, "cost": result.cost, "identical": ok})
    document = {"protocol_sha256": sha, "episodes": episodes, "closest_episode": closest, "arms": arms,
                "compared": compared, "identical": same, "rows": rows, "run_sha256": s5.run_digest()}
    write_json(Path(args.out), document)
    print(f"replayed {compared} runs of episodes {episodes} (closest {closest}): {same} identical -> {args.out}")
    return 0 if same == compared else 1


def command_dry_run(args: argparse.Namespace) -> int:
    """Rehearse the held-out and mechanism stages on spare episodes with an uncommitted protocol."""
    selects = r5.load_selects()
    frequency, pilot = read_json(s5.FREQUENCY_PATH), lp.read_gz(r5.PILOT_PATH)
    protocol = r5.build_protocol(selects, frequency, pilot, commit=s3.git("rev-parse", "HEAD"))
    protocol["heldout"] = {**protocol["heldout"], "namespace": s5.NAMESPACES["dry_run"], "episodes": [0, args.episodes]}
    protocol["mechanism"] = {**protocol["mechanism"], "namespace": s5.NAMESPACES["dry_run"] + "-mechanism",
                             "curve": {"x4": [0, args.episodes], "x8": [0, args.episodes]},
                             "samples": {**protocol["mechanism"]["samples"], "x4": 2 * args.episodes,
                                         "x8": args.episodes, "first_episode": 0}}
    out = Path(args.out)
    path = out / "protocol.json"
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
    _, _, heldout, mechanism = load_all(path, out, out)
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
