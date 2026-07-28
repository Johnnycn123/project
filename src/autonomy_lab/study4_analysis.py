"""STUDY-004 rehearsal, analysis, tables, figures and replays. Nothing here can change a run: the run digest leaves
this module out.

The analysis reads only the frozen protocol, the inputs whose SHA-256 it froze and the held-out records it planned.
Every planned (arm, episode) must be present once, under the protocol's digest, run digest, namespace and method,
with a finite cost; a missing candidate is never dropped from a minimum. Any mismatch stops the command with status 2
and writes nothing.

Four kinds of number are kept apart in the results: exact inequalities between expectations (the sandwich
E L <= V* <= E U, conditional on the frozen families), confidence statements from independent held-out episodes
(bounds and intervals), the deployed rules' paired comparisons, and evaluator references that no rule can deploy
(the per-episode minima inside L and U, the free symbol, the true-queue oracle).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from . import family_bounds as fb
from . import ladder_profile as lp
from . import stats, svgplot
from . import study3 as s3
from . import study4 as s4
from . import study4_family as f4
from .calibration import derive_seed
from .fleet import make_scenario, run_episode
from .numeric import ordered_sum
from .study import config_from_dict, config_to_dict, digest, method_from_dict, read_json, sha256_file, write_json

RESULTS_PATH = s4.STUDY_DIR / "results.json"
TABLES_PATH = s4.STUDY_DIR / "tables.md"
REPLAY_PATH = s4.STUDY_DIR / "replay.json"
DRYRUN_DIR = s4.STUDY_DIR / "dryrun"
FIGURES_DIR = Path("docs") / "reports" / "figures"
ROLE_ZH = {"main": "主工况 ×8", "mechanism": "机制对照 ×4"}
ACTIONS_ZH = {"exclusive": "互斥", "progressive": "渐进"}
READING_ZH = {"supported": "支持族内存在 δ_J 量级的优势", "excluded": "排除 δ_J 量级的优势", "undecided": "未决",
              "undecided (tails)": "未决（t 与自助读法不一致）"}


class IntegrityError(ValueError):
    """An input is not exactly what the protocol froze or planned; nothing is published from it."""


# --- inputs ----------------------------------------------------------------------------------------------------------


def check_protocol_inputs(protocol: dict) -> list[str]:
    checked = []
    expected = {"antecedent": s4.ANTECEDENT_PATH, "antecedent_plan": s4.ANTECEDENT_PLAN_PATH,
                "select": f4.SELECT_PATH, "profile": s4.PROFILE_PATH}
    if not expected.keys() <= protocol["inputs"]["files"].keys():
        raise IntegrityError("protocol omits a required analysis input")
    for name, entry in protocol["inputs"]["files"].items():
        path = Path(entry["path"])
        if name in expected and path.resolve() != expected[name].resolve():
            raise IntegrityError(f"input {name} does not point to the file used by the analysis")
        if not path.is_file() or sha256_file(path) != entry["sha256"]:
            raise IntegrityError(f"input {name} ({entry['path']}) is not the one the protocol froze")
        checked.append(name)
    return checked


def load_records(protocol: dict, protocol_sha: str, directory: Path, label: str = "heldout",
                 arms: list | None = None, episodes: list | None = None) -> dict:
    """Every planned run of ``label``, checked: arm -> episode -> record."""
    manifest_path = directory / f"{label}-manifest.json"
    if not manifest_path.exists():
        raise IntegrityError(f"no manifest {manifest_path}")
    manifest = read_json(manifest_path)
    if manifest["protocol_sha256"] != protocol_sha or manifest["run_sha256"] != protocol["inputs"]["run_sha256"]:
        raise IntegrityError(f"{label}: the runs are not of this protocol and code")
    names = arms if arms is not None else protocol["arm_order"]
    first, last = protocol["heldout"]["episodes"]
    planned = list(range(first, last)) if episodes is None else list(episodes)
    namespace = f4.NAMESPACES["dry_run"] if label == "dryrun" else protocol["heldout"]["namespace"]
    ticks = protocol["horizon"]["ticks"] if label == "horizon" else None
    scope = {"label": label, "namespace": namespace, "ticks": ticks}
    if (any(k not in manifest or manifest[k] != v for k, v in scope.items())
            or manifest["episodes"] != [planned[0], planned[-1] + 1]
            or manifest["runs"] != len(planned) * len(names) or manifest["failed_runs"] != 0
            or set(manifest["files"]) != {protocol["arms"][a]["role"] for a in names}):
        raise IntegrityError(f"{label}: manifest does not match the planned runs")
    out: dict = {}
    for role in protocol["conditions"]:
        mine = [a for a in names if protocol["arms"][a]["role"] == role]
        if not mine:
            continue
        entry = manifest["files"].get(role)
        if entry is None:
            raise IntegrityError(f"{label}: no file for {role}")
        # A copied bundle must be self-contained, even when the original checkout still exists.
        path = directory / f"{label}-{role}.json.gz"
        if Path(entry["path"]).name != path.name or not path.is_file() or sha256_file(path) != entry["file_sha256"]:
            raise IntegrityError(f"{label}: {path} is not the file the manifest lists")
        raw = gzip.decompress(path.read_bytes())
        if hashlib.sha256(raw).hexdigest() != entry["content_sha256"]:
            raise IntegrityError(f"{label}: wrong content digest for {path}")
        document = json.loads(raw)
        if any(k not in document or document[k] != v for k, v in scope.items()):
            raise IntegrityError(f"{label}: wrong label, namespace or horizon in {path}")
        if (document["protocol_sha256"], document["run_sha256"], document["role"]) != (
                protocol_sha, protocol["inputs"]["run_sha256"], role):
            raise IntegrityError(f"{label}: {path} belongs to another protocol, code or condition")
        if set(document["arms"]) != set(mine) or set(entry["outcomes_sha256"]) != set(mine):
            raise IntegrityError(f"{label}: {path} holds arms {sorted(set(document['arms']) ^ set(mine))} "
                                 "outside or missing from the plan")
        for arm in mine:
            method_sha = digest(protocol["arms"][arm]["method"])
            records = document["arms"][arm]
            episodes = [r["episode"] for r in records]
            if sorted(episodes) != planned:
                raise IntegrityError(f"{label}: {arm} has episodes other than the planned ones "
                                     f"(duplicates or gaps among {len(episodes)})")
            for r in records:
                if r["method_sha256"] != method_sha:
                    raise IntegrityError(f"{label}: {arm} episode {r['episode']} ran another method")
                if r["status"] != "ok" or type(r.get("cost")) not in (int, float) or not math.isfinite(r["cost"]):
                    raise IntegrityError(f"{label}: {arm} episode {r['episode']} failed or has a non-finite cost")
            fields = ("episode", "status", "cost", "group_costs", "counts", "ledger", "metrics")
            if digest([{k: r[k] for k in fields} for r in records]) != entry["outcomes_sha256"][arm]:
                raise IntegrityError(f"{label}: wrong outcome digest for {arm}")
            out[arm] = {r["episode"]: r for r in records}
    return out


# --- the analysis ------------------------------------------------------------------------------------------------------


def _interval(values, level) -> dict:
    return stats.mean_interval(values, level).as_dict()


def _same_outcome(a: dict, b: dict) -> bool:
    return all(a.get(k) == b.get(k) for k in ("cost", "group_costs", "metrics", "counts", "ledger"))


def mechanism(records: dict) -> dict:
    """Charged-frame actions, results sent and message-driven changes, airtime and control use, summed."""
    out = {"frames": {}, "sent": {}, "message_changed": 0, "feedback_us": 0, "missed_ticks": 0, "episodes": 0,
           "measurements": {}}
    for r in records.values():
        out["episodes"] += 1
        out["feedback_us"] += r["ledger"]["feedback"]
        out["missed_ticks"] += r["counts"]["missed_ticks"]
        for k, v in r["counts"].items():
            if k.startswith("measurements_"):
                out["measurements"][k] = out["measurements"].get(k, 0) + v
        for k, v in (r.get("diagnostics") or {}).get("counts", {}).items():
            if k.startswith("frames|"):
                out["frames"][k.split("|", 1)[1]] = out["frames"].get(k.split("|", 1)[1], 0) + v
            elif k.startswith("sent|"):
                out["sent"][k.split("|", 1)[1]] = out["sent"].get(k.split("|", 1)[1], 0) + v
            elif k.startswith("message_changed|"):
                out["message_changed"] += v
    return out


def analyze(protocol: dict, protocol_sha: str, records: dict, antecedent: dict, *, horizon: dict | None = None,
            episodes: list | None = None) -> dict:
    inference = protocol["inference"]
    delta, alpha = inference["delta_J"], inference["bounds"]["alpha"]
    level = inference["calibrated"]["level"]
    first, last = protocol["heldout"]["episodes"]
    episodes = list(range(first, last)) if episodes is None else episodes
    costs = {arm: {e: r["cost"] for e, r in recs.items()} for arm, recs in records.items()}
    results = {"protocol_sha256": protocol_sha, "run_sha256": protocol["inputs"]["run_sha256"], "delta_J": delta,
               "episodes": len(episodes), "families": {}, "conditions": {}}
    for key, fam in protocol["families"].items():
        role, actions = key.split("/")
        silent, paid, a0, b0 = fam["A"], fam["B"], fam["a0"], fam["b0"]
        bounds = fb.episode_bounds(costs, silent, paid, a0, b0, episodes)
        boot = inference["bounds"]["bootstrap"]
        joint = fb.joint_bounds(bounds, alpha, delta, seed=derive_seed(*boot["seed"], key),
                                resamples=boot["resamples"])
        secondary = fb.simultaneous(costs, silent, paid, a0, b0, episodes, inference["simultaneous"]["alpha"])
        series = lambda arm: [costs[arm][e] for e in episodes]
        diff = lambda x, y: [a - b for a, b in zip(series(x), series(y))]
        terms = {"S - N": diff(a0, fam["N"]), "N - M": diff(fam["N"], fam["M"]), "M - Q": diff(fam["M"], b0),
                 "N - Q": diff(fam["N"], b0)}
        v = diff(a0, b0)
        residual = max(abs(v[i] - (terms["S - N"][i] + terms["N - M"][i] + terms["M - Q"][i]))
                       for i in range(len(episodes)))
        q_method = protocol["arms"][b0]["method"]
        ignores = q_method["policy"].get("split", "") != "symbol" and q_method["policy"]["kind"] != "quantized"
        identical = sum(_same_outcome(records[fam["M"]][e], records[b0][e]) for e in episodes)
        argmax_u = max(range(len(episodes)), key=lambda i: (bounds["U"][i], -i))
        argmin_l = min(range(len(episodes)), key=lambda i: (bounds["L"][i], i))
        increments = {}
        for family_name, members, winner in (("A", silent, a0), ("B", paid, b0)):
            kinds = {a: protocol["arms"][a]["kind"] for a in members}
            cal = {a: protocol["arms"][a].get("selection_mean_J") for a in members}
            old = [a for a in members if kinds[a] in ("anchor", "shared_old", "own_old")]
            new = [a for a in members if kinds[a] in ("anchor", "shared_new", "own_new")]
            best_old = min(old, key=lambda a: (cal[a], a))
            best_new = min(new, key=lambda a: (cal[a], a))
            increments[family_name] = {"best_old": best_old, "best_new": best_new,
                                       "new_minus_old": _interval(diff(best_new, best_old), 0.95)
                                       if best_old != best_new else None,
                                       "heldout_means": {a: ordered_sum(series(a)) / len(episodes) for a in members}}
        results["families"][key] = {
            "role": role, "actions": actions, "A": silent, "B": paid, "a0": a0, "b0": b0,
            "bounds": {"joint": joint, "simultaneous": secondary,
                       "width": {"A": fb.width_sources(costs, silent, a0, episodes),
                                 "B": fb.width_sources(costs, paid, b0, episodes)},
                       "per_episode": {k: bounds[k] for k in ("L", "U")},
                       "argmin_counts": {"A": {a: bounds["argmin_A"].count(a) for a in silent},
                                         "B": {b: bounds["argmin_B"].count(b) for b in paid}},
                       "closest": {"largest_U": {"episode": episodes[argmax_u], "U": bounds["U"][argmax_u],
                                                 "argmin_B": bounds["argmin_B"][argmax_u]},
                                   "smallest_L": {"episode": episodes[argmin_l], "L": bounds["L"][argmin_l],
                                                  "argmin_A": bounds["argmin_A"][argmin_l]}}},
            "V": {"adjusted": _interval(v, level), "nominal": _interval(v, 0.95)},
            "decomposition": {name: _interval(values, 0.95) for name, values in terms.items()},
            "decomposition_residual": residual,
            "identity": {"applies": ignores, "identical": identical, "episodes": len(episodes),
                         "holds": identical == len(episodes) if ignores else None},
            "free": _interval(diff(a0, fam["F"]), 0.95), "oracle": _interval(diff(a0, fam["oracle"]), 0.95),
            "increments": increments,
            "means": {arm: ordered_sum(series(arm)) / len(episodes)
                      for arm in [a0, b0, fam["N"], fam["M"], fam["F"], fam["oracle"]]},
            "mechanism": {name: mechanism(records[arm]) for name, arm in
                          (("S", a0), ("N", fam["N"]), ("Q", b0), ("M", fam["M"]), ("F", fam["F"]),
                           ("oracle", fam["oracle"]))},
        }
    for role in protocol["conditions"]:
        ex, pr = results["families"][f"{role}/exclusive"], results["families"][f"{role}/progressive"]
        series = lambda arm: [costs[arm][e] for e in episodes]
        v_ex = [a - b for a, b in zip(series(ex["a0"]), series(ex["b0"]))]
        v_pr = [a - b for a, b in zip(series(pr["a0"]), series(pr["b0"]))]
        reading = antecedent["conditions"][role]["antecedent"]
        results["conditions"][role] = {
            "name": protocol["conditions"][role]["name"],
            "I": {"adjusted": _interval([a - b for a, b in zip(v_ex, v_pr)], level),
                  "nominal": _interval([a - b for a, b in zip(v_ex, v_pr)], 0.95)},
            "antecedent": reading, "antecedent_parts": antecedent["conditions"][role]["parts"],
            "h2": ("judged conditionally" if reading == "covered"
                   else f"not judged: the antecedent is {reading}; the bounds hold within the condition only")}
    if horizon is not None:
        results["horizon"] = {}
        for key, fam in protocol["families"].items():
            hc = {arm: {e: r["cost"] for e, r in horizon[arm].items()} for arm in (fam["a0"], fam["b0"])}
            v = [hc[fam["a0"]][e] - hc[fam["b0"]][e] for e in episodes]
            results["horizon"][key] = {"V": _interval(v, 0.95), "ticks": protocol["horizon"]["ticks"]}
        for role in protocol["conditions"]:
            ex, pr = protocol["families"][f"{role}/exclusive"], protocol["families"][f"{role}/progressive"]
            hc = lambda arm, e: horizon[arm][e]["cost"]
            i = [(hc(ex["a0"], e) - hc(ex["b0"], e)) - (hc(pr["a0"], e) - hc(pr["b0"], e)) for e in episodes]
            results["horizon"][f"{role}/I"] = {"I": _interval(i, 0.95)}
    return results


# --- tables -----------------------------------------------------------------------------------------------------------


def _fmt(entry: dict, digits: int = 5) -> str:
    return f"{entry['mean']:+.{digits}f} [{entry['low']:+.{digits}f}, {entry['high']:+.{digits}f}]"


def render_tables(protocol: dict, results: dict, antecedent: dict, select: dict) -> str:
    lines = ["# STUDY-004 表格", "", f"由 `python -B tools/run_study4.py tables` 从冻结协议与留出记录生成。"
             f"留出 {results['episodes']} 个独立回合；δ_J = {results['delta_J']}。", ""]
    lines += ["## 1　H2 前件", "", "| 工况 | 时间比值 [95%] | 消息增量 Brier [95%] | 到达时刻 / 符号 | 挤占份额 | 前件 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for role, e in antecedent["conditions"].items():
        p = e["predictability"]["contrasts"]
        lines.append(f"| {ROLE_ZH[role]} | {e['ratio']['ratio']:.3f} [{e['ratio']['low']:.3f}, {e['ratio']['high']:.3f}]，"
                     f"{e['parts']['ratio']} | {_fmt(p['message'])}，{e['parts']['predictability']} | "
                     f"{p['timing']['mean']:+.5f} / {p['symbol']['mean']:+.5f} | "
                     f"{e['crowding']['counts']['crowded']}/{e['crowding']['counts']['charged']}，{e['parts']['crowding']} | "
                     f"{e['antecedent']} |")
    lines += ["", "## 2　校准与族", "", "| 工况 / 格 | 不同候选 | 去重 | 选中 | 选中类型 | 选择期 J | 新方法 − 旧方法（选择期） |",
              "| --- | ---: | ---: | ---: | --- | ---: | ---: |"]
    for role, entry in select["conditions"].items():
        for cell, c in entry["cells"].items():
            chosen = c["candidates"][c["selected"]]
            lines.append(f"| {ROLE_ZH[role]} {cell} | {c['distinct']} | {len(c['duplicates'])} | {c['selected']} | "
                         f"{chosen['kind']} | {chosen['mean_J']:.5f} | {c['new_minus_old_J']:+.5f} |")
    lines += ["", "## 3　冻结族的期望净价值界", "",
              "每组 E L 的单侧下限与 E U 的单侧上限各取 α/2 = 0.025，组内联合名义置信水平为 95%。t 与按回合自助的读法须一致。",
              "", "| 工况 / 动作集 | E L 均值 | E L 下限 (t / 自助) | E U 均值 | E U 上限 (t / 自助) | 读法 | 同时区间（次要） |",
              "| --- | ---: | --- | ---: | --- | --- | --- |"]
    for key, f in results["families"].items():
        j, s = f["bounds"]["joint"], f["bounds"]["simultaneous"]
        lines.append(f"| {ROLE_ZH[f['role']]} {ACTIONS_ZH[f['actions']]} | {j['E_L']['mean']:+.5f} | "
                     f"{j['E_L']['lower_t']:+.5f} / {j['E_L']['lower_bootstrap']:+.5f} | {j['E_U']['mean']:+.5f} | "
                     f"{j['E_U']['upper_t']:+.5f} / {j['E_U']['upper_bootstrap']:+.5f} | {READING_ZH[j['reading']]} | "
                     f"[{s['lower']:+.5f}, {s['upper']:+.5f}] |")
    lines += ["", "上界宽度的来源：E(U − L) = E R_A + E R_B，每项 = 选择误差 + 逐回合排名噪声。", "",
              "| 工况 / 动作集 | E R_A | 其中选择误差 | E R_B | 其中选择误差 | 最大 U 的回合 | 最小 L 的回合 |",
              "| --- | ---: | ---: | ---: | ---: | --- | --- |"]
    for key, f in results["families"].items():
        w, c = f["bounds"]["width"], f["bounds"]["closest"]
        lines.append(f"| {ROLE_ZH[f['role']]} {ACTIONS_ZH[f['actions']]} | {w['A']['mean_regret']:.5f} | "
                     f"{w['A']['selection']:.5f} | {w['B']['mean_regret']:.5f} | {w['B']['selection']:.5f} | "
                     f"{c['largest_U']['episode']}：{c['largest_U']['U']:+.5f} | "
                     f"{c['smallest_L']['episode']}：{c['smallest_L']['L']:+.5f} |")
    lines += ["", "## 4　校准对与分解", "", "| 工况 / 动作集 | V = S − Q（调整） | S − N | N − M | M − Q | 恒等 M ≡ Q | 免费符号 S − F | 真队列参照 S − 神谕 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key, f in results["families"].items():
        d, ident = f["decomposition"], f["identity"]
        identity = (f"适用，{ident['identical']}/{ident['episodes']}" if ident["applies"]
                    else f"不适用，{ident['identical']}/{ident['episodes']} 相同")
        lines.append(f"| {ROLE_ZH[f['role']]} {ACTIONS_ZH[f['actions']]} | {_fmt(f['V']['adjusted'])} | "
                     f"{_fmt(d['S - N'])} | {_fmt(d['N - M'])} | {_fmt(d['M - Q'])} | {identity} | "
                     f"{_fmt(f['free'])} | {_fmt(f['oracle'])} |")
    lines += ["", "| 工况 | 交互差 I（调整） | 前件 | H2 |", "| --- | --- | --- | --- |"]
    for role, c in results["conditions"].items():
        lines.append(f"| {ROLE_ZH[role]} | {_fmt(c['I']['adjusted'])} | {c['antecedent']} | {c['h2']} |")
    lines += ["", "## 5　新方法相对旧方法（按选择期各自最优，留出配对，95%）", "",
              "| 工况 / 动作集 / 族 | 旧方法最优 | 新方法最优 | J(新) − J(旧) |", "| --- | --- | --- | --- |"]
    for key, f in results["families"].items():
        for name, inc in f["increments"].items():
            text = "同一规则" if inc["new_minus_old"] is None else _fmt(inc["new_minus_old"])
            lines.append(f"| {ROLE_ZH[f['role']]} {ACTIONS_ZH[f['actions']]} {name} | {inc['best_old']} | "
                         f"{inc['best_new']} | {text} |")
    if "horizon" in results:
        lines += ["", f"## 6　更长时域（{protocol['horizon']['ticks']} 拍）的边界敏感性", "",
                  "| 量 | 主样本 | 更长时域 |", "| --- | --- | --- |"]
        for key, f in results["families"].items():
            lines.append(f"| V {key} | {_fmt(f['V']['nominal'])} | {_fmt(results['horizon'][key]['V'])} |")
        for role, c in results["conditions"].items():
            lines.append(f"| I {role} | {_fmt(c['I']['nominal'])} | {_fmt(results['horizon'][f'{role}/I']['I'])} |")
    lines += ["", "## 7　机制（校准臂，计分期合计）", "",
              "| 工况 / 动作集 / 臂 | 精 / 快 / 渐进 / 跳过 | 上信道 精 / 精化 / 粗 / 未发 | 消息改变决定 | 反馈空口 µs/回合 | 漏拍/回合 |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
    for key, f in results["families"].items():
        for name in ("S", "N", "Q", "M", "F", "oracle"):
            m = f["mechanism"][name]
            frames, sent, n = m["frames"], m["sent"], max(m["episodes"], 1)
            lines.append(f"| {ROLE_ZH[f['role']]} {ACTIONS_ZH[f['actions']]} {name} | "
                         f"{frames.get('precise', 0)} / {frames.get('fast', 0)} / {frames.get('progressive', 0)} / "
                         f"{frames.get('skipped', 0)} | "
                         f"{sum(v for k, v in sent.items() if k.endswith('|precise'))} / "
                         f"{sum(v for k, v in sent.items() if k.endswith('|refine'))} / "
                         f"{sum(v for k, v in sent.items() if k.endswith('|fast'))} / "
                         f"{sum(v for k, v in sent.items() if k.endswith('|none'))} | {m['message_changed']} | "
                         f"{m['feedback_us'] / n:.0f} | {m['missed_ticks'] / n:.2f} |")
    return "\n".join(lines) + "\n"


# --- figures ----------------------------------------------------------------------------------------------------------


def bounds_figure(results: dict) -> str:
    panels = []
    for key, f in results["families"].items():
        j = f["bounds"]["joint"]
        rows = [{"label": "族界 [E L 下限, E U 上限]", "mean": (j["E_L"]["mean"] + j["E_U"]["mean"]) / 2,
                 "low": j["E_L"]["lower_t"], "high": j["E_U"]["upper_t"], "series": 0,
                 "tip": f"E L ≥ {j['E_L']['lower_t']:+.5f}，E U ≤ {j['E_U']['upper_t']:+.5f}；{READING_ZH[j['reading']]}"},
                {"label": "E L 与 E U 的样本均值", "mean": j["E_L"]["mean"], "low": j["E_L"]["mean"],
                 "high": j["E_U"]["mean"], "series": 1},
                {"label": "校准对 V（调整区间）", "mean": f["V"]["adjusted"]["mean"], "low": f["V"]["adjusted"]["low"],
                 "high": f["V"]["adjusted"]["high"], "series": 2},
                {"label": "同时区间（次要）", "mean": (f["bounds"]["simultaneous"]["lower"]
                                                + f["bounds"]["simultaneous"]["upper"]) / 2,
                 "low": f["bounds"]["simultaneous"]["lower"], "high": f["bounds"]["simultaneous"]["upper"], "series": 3}]
        panels.append({"title": f"{ROLE_ZH[f['role']]} · {ACTIONS_ZH[f['actions']]}", "rows": rows})
    return svgplot.interval_panels(panels, title="冻结族内付费相对静默的最佳期望净价值 V* 的界",
                                   subtitle=f"正值有利于付费反馈；阴影为 ±δ_J = ±{results['delta_J']}；"
                                            f"{results['episodes']} 个留出回合",
                                   x_label="J 的差（静默 − 付费）", band=results["delta_J"], columns=2)


def decomposition_figure(results: dict) -> str:
    panels = []
    for key, f in results["families"].items():
        d = f["decomposition"]
        rows = [{"label": "V = S − Q", "series": 0, **{k: f["V"]["nominal"][k] for k in ("mean", "low", "high")}},
                {"label": "S − N 占用与选策", "series": 1, **{k: d["S - N"][k] for k in ("mean", "low", "high")}},
                {"label": "N − M 常量下两规则", "series": 1, **{k: d["N - M"][k] for k in ("mean", "low", "high")}},
                {"label": "M − Q 固定规则的内容", "series": 1, **{k: d["M - Q"][k] for k in ("mean", "low", "high")}},
                {"label": "S − F 免费符号（诊断）", "series": 2, **{k: f["free"][k] for k in ("mean", "low", "high")}}]
        panels.append({"title": f"{ROLE_ZH[f['role']]} · {ACTIONS_ZH[f['actions']]}", "rows": rows})
    return svgplot.interval_panels(panels, title="校准对的净价值与三项分解（95%）",
                                   subtitle="正值有利于减号后的臂；阴影为 ±δ_J；读取真实队列的阈值参照见表格第 4 节",
                                   x_label="J 的配对差", band=results["delta_J"], columns=2)


SELECTION_WINDOW = 0.05


def selection_figure(protocol: dict, results: dict) -> str:
    """Each frozen candidate's selection-stage mean against its held-out mean; the winners are labelled."""
    panels, outside = [], 0
    for key, f in results["families"].items():
        series = []
        best = min(protocol["arms"][arm]["selection_mean_J"] for name in ("A", "B")
                   for arm in f["increments"][name]["heldout_means"])
        for index, (name, family) in enumerate((("A", "静默族 A"), ("B", "付费族 B"))):
            points = []
            for arm, held in f["increments"][name]["heldout_means"].items():
                spec = protocol["arms"][arm]
                if spec["selection_mean_J"] > best + SELECTION_WINDOW:
                    outside += 1
                    continue
                winner = arm == (f["a0"] if name == "A" else f["b0"])
                points.append({"x": spec["selection_mean_J"], "y": held, "emphasis": winner,
                               "label": ("a₀" if name == "A" else "b₀") if winner else "",
                               "tip": f"{arm}（{spec['kind']}）：选择期 {spec['selection_mean_J']:.4f}，留出 {held:.4f}"})
            series.append({"series": index, "line": False, "points": points})
        panels.append({"title": f"{ROLE_ZH[f['role']]} · {ACTIONS_ZH[f['actions']]}", "x_label": "选择期平均 J",
                       "y_label": "留出平均 J", "series": series})
    return svgplot.xy_panels(panels, title="冻结候选在选择期与留出上的平均代价",
                             subtitle=f"每点一条冻结规则，放大的点是校准优胜者，越低越好；选择期比本格最好者高出 "
                                      f"{SELECTION_WINDOW} 以上的 {outside} 条规则（含始终快）不在图内",
                             legend=[(0, "静默族 A"), (1, "付费族 B")], columns=2)


def antecedent_figure(antecedent: dict) -> str:
    """The predictability part of H2's antecedent: Brier gains of the broadcast over the legal history."""
    rows = []
    for role, e in antecedent["conditions"].items():
        for index, name in enumerate(("message", "timing", "symbol")):
            c = e["predictability"]["contrasts"][name]
            label = {"message": "消息合计", "timing": "其中到达时刻", "symbol": "其中符号"}[name]
            rows.append({"label": f"{ROLE_ZH[role]} {label}", "mean": c["mean"], "low": c["low"], "high": c["high"],
                         "series": index})
    margin = next(iter(antecedent["conditions"].values()))["predictability"]["margin"]
    return svgplot.interval_panels([{"title": f"Brier(H) − Brier(H+T+S) 及其两部分（95%），门槛 {margin}", "rows": rows}],
                                   title="H2 前件：广播使送达预测改善了多少",
                                   subtitle="正值表示消息改善预测；阴影为 ±门槛",
                                   x_label="Brier 分数之差", band=margin, columns=1)


# --- commands ----------------------------------------------------------------------------------------------------------


def _load(protocol_path: Path, require_commit: bool = False) -> tuple[dict, str]:
    protocol = read_json(protocol_path)
    return protocol, sha256_file(protocol_path)


def command_analyze(args: argparse.Namespace) -> int:
    try:
        protocol, sha = _load(Path(args.protocol))
        check_protocol_inputs(protocol)
        heldout = Path(args.heldout)
        records = load_records(protocol, sha, heldout)
        horizon_arms = f4.horizon_arms(protocol)
        horizon = load_records(protocol, sha, heldout, "horizon", horizon_arms)
        antecedent = read_json(s4.ANTECEDENT_PATH)
        results = analyze(protocol, sha, records, antecedent, horizon=horizon)
    except (IntegrityError, fb.IncompleteFamily, KeyError) as error:
        print(f"analysis stopped: {error}")
        return 2
    write_json(Path(args.out), results)
    for key, f in results["families"].items():
        j = f["bounds"]["joint"]
        print(f"{key:24s} E L >= {j['E_L']['lower_t']:+.5f}, E U <= {j['E_U']['upper_t']:+.5f}: {j['reading']}; "
              f"V {f['V']['adjusted']['mean']:+.5f}")
    print(f"-> {args.out}")
    return 0


def command_tables(args: argparse.Namespace) -> int:
    protocol, sha = _load(Path(args.protocol))
    check_protocol_inputs(protocol)
    results = read_json(Path(args.results))
    if results["protocol_sha256"] != sha:
        print("tables stopped: the results are not of this protocol")
        return 2
    text = render_tables(protocol, results, read_json(s4.ANTECEDENT_PATH), lp.read_gz(f4.SELECT_PATH))
    Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    print(f"tables -> {args.out}")
    return 0


def command_figures(args: argparse.Namespace) -> int:
    results = read_json(Path(args.results))
    protocol, sha = _load(Path(args.protocol))
    check_protocol_inputs(protocol)
    if results["protocol_sha256"] != sha:
        print("figures stopped: the results are not of this protocol")
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    documents = {"study004_bounds.svg": bounds_figure(results),
                 "study004_decomposition.svg": decomposition_figure(results),
                 "study004_selection.svg": selection_figure(protocol, results),
                 "study004_antecedent.svg": antecedent_figure(read_json(s4.ANTECEDENT_PATH))}
    for name, text in documents.items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"figures {sorted(documents)} -> {out}")
    return 0


def command_replay(args: argparse.Namespace) -> int:
    """Rerun held-out episodes of the calibrated arms from scenario generation and compare with the records."""
    protocol, sha = _load(Path(args.protocol))
    check_protocol_inputs(protocol)
    records = load_records(protocol, sha, Path(args.heldout))
    profile = s3.load_profile(s4.PROFILE_PATH)
    compared, same = 0, 0
    episodes = list(range(protocol["heldout"]["episodes"][0], protocol["heldout"]["episodes"][0] + args.episodes))
    for arm in f4.horizon_arms(protocol):
        spec = protocol["arms"][arm]
        c = protocol["conditions"][spec["role"]]
        config = config_from_dict(c["config"])
        for e in episodes:
            scenario = make_scenario(config, protocol["heldout"]["namespace"], c["name"], e)
            result = run_episode(config, scenario, method_from_dict(spec["method"]), profile,
                                 diagnose=f4.detailed(spec))
            record = records[arm][e]
            compared += 1
            same += all(getattr(result, k) == record[k] if k != "group_costs" else list(result.group_costs) == record[k]
                        for k in ("cost", "group_costs", "metrics", "counts", "ledger"))
    document = {"protocol_sha256": sha, "episodes": episodes, "arms": f4.horizon_arms(protocol), "compared": compared,
                "identical": same, "run_sha256": s4.run_digest()}
    write_json(Path(args.out), document)
    print(f"replayed {compared} runs of episodes {episodes}: {same} identical -> {args.out}")
    return 0 if same == compared else 1


def command_replay_antecedent(args: argparse.Namespace) -> int:
    """Rerun the first probe episodes of both conditions with this code and compare with the committed probes."""
    check_protocol_inputs(read_json(f4.PROTOCOL_PATH))
    frozen = read_json(s4.ANTECEDENT_PATH)
    for key, path in (("probes", s4.PROBES_PATH), ("predict", s4.PREDICT_PATH)):
        if sha256_file(path) != frozen[key + "_sha256"]:
            raise IntegrityError(f"{key} does not match the frozen antecedent analysis")
    plan = read_json(s4.ANTECEDENT_PLAN_PATH)
    s4.check_antecedent_plan(plan)
    progressive, predict = lp.read_gz(s4.PROBES_PATH), lp.read_gz(s4.PREDICT_PATH)
    s4._init({"ladder": str(s4.PROFILE_PATH)})
    compared, same = 0, 0
    for role in s4.CONDITIONS:
        c = s4.condition(role)
        config = config_to_dict(c["config"])
        probe = plan["probes"]["progressive"]
        for e in range(probe["episodes"][0], probe["episodes"][0] + args.episodes):
            out = s4._run(s4.task(["progressive", role, e], config, probe["namespace"], c["name"], e,
                                  s4.fixed_method("always_progressive", True, "silent", "progressive"),
                                  diagnose="raw", cpu_log=True, extract="probe_progressive"))
            compared += 1
            same += out["probe"] == progressive["conditions"][role][str(e)]
        part = plan["probes"]["predict"]["test"]
        method = s4.fixed_method("always_precise_quantized", False, "quantized", "precise", c["thresholds_us"])
        for e in range(part["episodes"][0], part["episodes"][0] + args.episodes):
            out = s4._run(s4.task(["predict", role, "test", e], config, part["namespace"], c["name"], e, method,
                                  record=True, trace=True, extract="probe_predict"))
            compared += 1
            same += out["rows"] == [r for r in predict["conditions"][role]["test"] if r["episode"] == e]
    document = {"probes_sha256": sha256_file(s4.PROBES_PATH), "predict_sha256": sha256_file(s4.PREDICT_PATH),
                "probes_run_sha256": progressive["meta"]["run_sha256"], "run_sha256": s4.run_digest(),
                "episodes_per_probe": args.episodes, "compared": compared, "identical": same}
    write_json(Path(args.out), document)
    print(f"replayed {compared} probe runs: {same} identical -> {args.out}")
    return 0 if same == compared else 1


def command_bounds_example(args: argparse.Namespace) -> int:
    examples = fb.worked_examples()
    document = {name: {"note": e["note"], "A": e["A"], "B": e["B"], "a0": e["a0"], "b0": e["b0"],
                       "values": {k: str(v) for k, v in e["values"].items() if not isinstance(v, dict)}}
                for name, e in examples.items()}
    write_json(Path(args.out), document)
    for name, e in document.items():
        print(name, e["values"])
    return 0


def command_dry_run(args: argparse.Namespace) -> int:
    """Rehearse the held-out stage end to end on spare episodes with an uncommitted protocol."""
    select, pilot = lp.read_gz(f4.SELECT_PATH), lp.read_gz(f4.PILOT_PATH)
    protocol = f4.build_protocol(select, pilot, commit=s3.git("rev-parse", "HEAD"), workers=args.workers)
    out = Path(args.out)
    path = out / "protocol.json"
    write_json(path, protocol)
    sha = sha256_file(path)
    episodes = list(range(f4.BUDGET["dry_run_episodes"]))
    f4.run_heldout(protocol, sha, args.workers, out, s4.RUNS_DIR / "dryrun_chunks",
                   namespace=f4.NAMESPACES["dry_run"], episodes=episodes, label="dryrun")
    records = load_records(protocol, sha, out, "dryrun", episodes=episodes)
    results = analyze(protocol, sha, records, read_json(s4.ANTECEDENT_PATH), episodes=episodes)
    write_json(out / "results.json", results)
    (out / "tables.md").write_text(render_tables(protocol, results, read_json(s4.ANTECEDENT_PATH), select),
                                   encoding="utf-8", newline="\n")
    for name, text in (("bounds.svg", bounds_figure(results)), ("decomposition.svg", decomposition_figure(results))):
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"dry run: {len(protocol['arms'])} arms x {len(episodes)} episodes -> {out}")
    return 0


def register(commands) -> None:
    common = {"protocol": str(f4.PROTOCOL_PATH), "heldout": str(f4.HELDOUT_DIR)}
    parser = commands.add_parser("analyze", help="bounds, contrasts and mechanisms from the held-out records")
    parser.add_argument("--protocol", default=common["protocol"])
    parser.add_argument("--heldout", default=common["heldout"])
    parser.add_argument("--out", default=str(RESULTS_PATH))
    parser.set_defaults(run=command_analyze)
    parser = commands.add_parser("tables", help="the report's tables from the results")
    parser.add_argument("--protocol", default=common["protocol"])
    parser.add_argument("--results", default=str(RESULTS_PATH))
    parser.add_argument("--out", default=str(TABLES_PATH))
    parser.set_defaults(run=command_tables)
    parser = commands.add_parser("figures", help="the report's figures from the results")
    parser.add_argument("--protocol", default=common["protocol"])
    parser.add_argument("--results", default=str(RESULTS_PATH))
    parser.add_argument("--out", default=str(FIGURES_DIR))
    parser.set_defaults(run=command_figures)
    parser = commands.add_parser("replay", help="rerun held-out episodes of the calibrated arms and compare")
    parser.add_argument("--protocol", default=common["protocol"])
    parser.add_argument("--heldout", default=common["heldout"])
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--out", default=str(REPLAY_PATH))
    parser.set_defaults(run=command_replay)
    parser = commands.add_parser("replay-antecedent", help="rerun the first probe episodes and compare")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--out", default=str(s4.ANTECEDENT_DIR / "replay.json"))
    parser.set_defaults(run=command_replay_antecedent)
    parser = commands.add_parser("bounds-example", help="the worked examples of the family bounds, exactly")
    parser.add_argument("--out", default=str(s4.STUDY_DIR / "bounds_examples.json"))
    parser.set_defaults(run=command_bounds_example)
    parser = commands.add_parser("dry-run", help="rehearse the held-out stage on spare episodes")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default=str(DRYRUN_DIR))
    parser.set_defaults(run=command_dry_run)
