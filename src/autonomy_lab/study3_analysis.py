"""STUDY-003 rehearsal, analysis, tables, figures and replays. Nothing here can change a run: the run digest
leaves this module out.

``analyze`` reads the committed held-out records and the frozen protocol only. It checks that every planned
(arm, episode) is present exactly once with the frozen protocol, run digest, namespace, method and
configuration, and stops without output otherwise. A failed run is kept: its episode leaves every paired
contrast and the arms are reported incomplete. The results separate the primary contrasts (Bonferroni-adjusted
over V_exclusive, V_progressive and I), the descriptive secondary contrasts, the hypotheses' verdicts and their
antecedents, and the mechanism: actions, results ready and sent, refinements on and off the air, decisions the
symbol changed, waits, processor and airtime ledgers.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from . import ladder_profile as lp
from . import stats, svgplot
from . import study3 as s3
from .enumeration import Action
from .fleet import make_scenario, run_episode
from .numeric import ordered_sum
from .study import digest, read_json, sha256_file, write_json

RESULTS_PATH = s3.STUDY_DIR / "results.json"
TABLES_PATH = s3.STUDY_DIR / "tables.md"
TRACE_PATH = s3.STUDY_DIR / "trace" / "trace.json"
ANCHOR_CHECK_PATH = s3.STUDY_DIR / "anchor" / "study001_check.json"
FIGURES_DIR = Path("docs") / "reports" / "figures"


class IntegrityError(ValueError):
    """Stored records are not exactly the runs the frozen protocol planned; nothing is published from them."""


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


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


def mechanism(records: list[dict]) -> dict:
    """Totals and per-episode means of one arm's diagnostics, ledgers and counts over complete episodes."""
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
    mean = lambda values: ordered_sum(list(values)) / n
    return {
        "episodes": n, "frames": frames, "decided": decided,
        "action_share": {k: v / decided for k, v in frames.items() if k != "skipped"} if decided else {},
        "sent": sent, "progressive_outcomes": outcomes,
        "in_time_share": refined / (refined + coarse) if refined + coarse else None,
        "message_changed": changed, "message_changed_share": changed / decided if decided else 0.0,
        "by_symbol": _sum_tables(records, "by_symbol"), "by_delay": _sum_tables(records, "by_delay"),
        "waits_us": _sum_tables(records, "waits_us"), "first_job_delay_us": _sum_tables(records, "first_job_delay_us"),
        "cpu_us_per_episode": {k: v / n for k, v in cpu.items()},
        "refine_mean_service_us": cpu.get("busy_us|progressive|refine", 0) / refine_jobs if refine_jobs > 0 else None,
        "precise_mean_service_us": cpu.get("busy_us|precise|precise", 0) / precise_frames if precise_frames else None,
        "ledger_us_per_episode": {k: mean(r["ledger"][k] for r in records) for k in LEDGER_KEYS},
        "cpu_busy_us_per_episode": mean(ordered_sum(r["ledger"]["cpu_busy"]) for r in records),
        "metrics": {k: mean(r["metrics"][k] for r in records) for k in METRIC_KEYS
                    if all(r["metrics"].get(k) is not None for r in records)},
        "counts_per_episode": {k: mean(r["counts"].get(k, 0) for r in records) for k in COUNT_KEYS},
        "wait_edges_us": records[0]["diagnostics"]["wait_edges_us"] if records else [],
        "delay_cuts_us": records[0]["diagnostics"]["delay_cuts_us"] if records else [],
    }


# --- the analysis ------------------------------------------------------------------------------------------------


def antecedents(arms: dict, opportunity: dict, condition: str, band: list) -> dict:
    """The hypotheses' conditions: the opportunity statistics that chose the condition, re-measured on the
    held-out always-progressive and always-precise references."""
    main = opportunity["conditions"][condition]
    always = arms["always_progressive"]["mechanism"]
    refine, precise = always["refine_mean_service_us"], arms["always_precise"]["mechanism"]["precise_mean_service_us"]
    share = always["in_time_share"]
    return {"opportunity_in_time_share": main["in_time_share"], "heldout_in_time_share": share, "in_time_band": band,
            "overlap_heldout": share is not None and band[0] <= share <= band[1],
            "low_increment_perception": opportunity["low_increment"], "heldout_refine_mean_us": refine,
            "heldout_precise_mean_us": precise,
            "low_increment_heldout": refine is not None and precise is not None and refine <= precise / 3,
            "h2_ratio": main["h2_ratio"], "h2_same_order": main["h2_same_order"]}


def analyze(protocol: dict, protocol_sha256: str, directory) -> dict:
    by_arm = load_records(protocol, protocol_sha256, Path(directory))
    first, last = protocol["heldout"]["episodes"]
    planned = list(range(first, last))
    complete = [e for e in planned if all(by_arm[arm][e]["status"] == "ok" for arm in protocol["arm_order"])]
    if len(complete) < 2:
        raise IntegrityError("fewer than two complete episodes: no paired interval can be formed")
    delta, level = protocol["metric"]["delta_J"], protocol["metric"]["level"]
    costs = {arm: {e: by_arm[arm][e]["cost"] for e in complete} for arm in protocol["arm_order"]}
    values = s3.contrast_values(costs, complete)
    primary = [name for name, _, _ in protocol["contrasts"]["primary"]]
    definitions = {pair[0]: pair[1:] for pair in protocol["contrasts"]["primary"] + protocol["contrasts"]["secondary"]}
    contrasts = {}
    for name, series in values.items():
        role = "primary" if name in primary else "secondary"
        entry = {"role": role, "definition": definitions.get(name), "nominal": stats.mean_interval(series, 0.95).as_dict()}
        if role == "primary":
            entry["adjusted"] = stats.mean_interval(series, level).as_dict()
            entry["labels"] = labels(entry["adjusted"], delta)
        contrasts[name] = entry
    residual = {r: max(abs(values[f"content_{r}"][i] + values[f"occupancy_{r}"][i] - values[f"V_{r}"][i])
                       for i in range(len(complete))) for r in ("exclusive", "progressive")}
    arms = {}
    for arm in protocol["arm_order"]:
        records = [by_arm[arm][e] for e in complete]
        arms[arm] = {"cost": stats.mean_interval([r["cost"] for r in records], 0.95).as_dict(),
                     "failed": sum(by_arm[arm][e]["status"] != "ok" for e in planned),
                     "mechanism": mechanism(records), "method": protocol["arms"][arm]["method"],
                     "profile": protocol["arms"][arm]["profile"]}
    opportunity = read_json(s3.OPPORTUNITY_PATH)
    band = read_json(s3.PLAN_PATH)["opportunity"]["in_time_band"]
    condition = antecedents(arms, opportunity, protocol["main_condition"]["name"], band)
    covered_h3 = (condition["low_increment_perception"] and condition["low_increment_heldout"]
                  and condition["overlap_heldout"])
    i_interval = contrasts["I"]["adjusted"]
    hypotheses = {
        "H2": {"primary": "V_exclusive", "second": "V_progressive",
               "V_exclusive": h2_verdict(contrasts["V_exclusive"]["adjusted"], delta),
               "V_progressive": h2_verdict(contrasts["V_progressive"]["adjusted"], delta),
               "antecedent": "covered" if condition["h2_same_order"] else "condition not covered"},
        "H3": {"sign": h3_sign(i_interval), "size": h3_size(i_interval, delta),
               "antecedent": "covered" if covered_h3 else "condition not covered",
               "positive_evidence": h3_sign(i_interval) == "positive" and covered_h3},
    }
    taken = {cell: arms[cell]["mechanism"]["frames"].get("progressive", 0) > 0
             for cell in ("progressive-silent", "progressive-quantized")}
    episode = complete[0]
    raw = {cell: costs[cell][episode] for cell in ("exclusive-silent", "exclusive-quantized", "progressive-silent",
                                                    "progressive-quantized")}
    v_ex = raw["exclusive-silent"] - raw["exclusive-quantized"]
    v_pr = raw["progressive-silent"] - raw["progressive-quantized"]
    reconstruction = {"episode": episode, "costs": raw, "V_exclusive": v_ex, "V_progressive": v_pr, "I": v_ex - v_pr,
                      "matches": {"V_exclusive": v_ex == values["V_exclusive"][0],
                                  "V_progressive": v_pr == values["V_progressive"][0],
                                  "I": v_ex - v_pr == values["I"][0]}}
    return {
        "study": "STUDY-003", "protocol_sha256": protocol_sha256, "run_sha256": protocol["inputs"]["run_sha256"],
        "main_condition": {k: protocol["main_condition"][k] for k in ("name", "spec", "thresholds_us", "status")},
        "working_point": protocol["working_point"],
        "episodes": {"planned": len(planned), "complete": len(complete),
                     "incomplete": [e for e in planned if e not in complete]},
        "delta_J": delta, "level": level, "contrasts": contrasts, "decomposition_residual": residual,
        "arms": arms, "antecedents": condition, "hypotheses": hypotheses,
        "action_coverage": {"progressive_taken": taken, "neither_frozen_rule_refines": not any(taken.values())},
        "reconstruction": reconstruction,
    }


def command_analyze(args: argparse.Namespace) -> int:
    protocol_path = Path(args.protocol)
    protocol = read_json(protocol_path)
    try:
        results = analyze(protocol, sha256_file(protocol_path), Path(args.heldout))
    except (IntegrityError, KeyError, TypeError, FileNotFoundError) as error:
        print(f"analysis stopped: {type(error).__name__}: {error}")
        return 2
    write_json(Path(args.out), results)
    h = results["hypotheses"]
    print(f"{results['episodes']['complete']} complete episodes; I {results['contrasts']['I']['adjusted']['mean']:+.5f} "
          f"({h['H3']['sign']}, {h['H3']['size']}); H2 {h['H2']['V_exclusive']} -> {args.out}")
    return 0


# --- tables ------------------------------------------------------------------------------------------------

ARM_ZH = {"exclusive-silent": "互斥·静默", "exclusive-null": "互斥·空广播", "exclusive-quantized": "互斥·量化",
          "exclusive-free": "互斥·免费（诊断）", "progressive-silent": "渐进·静默", "progressive-null": "渐进·空广播",
          "progressive-quantized": "渐进·量化", "progressive-free": "渐进·免费（诊断）",
          "always_precise": "参照：始终精（互斥·静默）", "always_progressive": "参照：始终渐进（渐进·静默）",
          "anchor_precise": "参照：STUDY-001 轮廓始终精"}
CONTRAST_ZH = {
    "V_exclusive": "V（互斥）= J(静默) − J(量化)", "V_progressive": "V（渐进）= J(静默) − J(量化)",
    "I": "交互差 I = V（互斥） − V（渐进）",
    "content_exclusive": "内容（互斥）= J(空广播) − J(量化)", "occupancy_exclusive": "占用与策略响应（互斥）= J(静默) − J(空广播)",
    "content_progressive": "内容（渐进）= J(空广播) − J(量化)", "occupancy_progressive": "占用与策略响应（渐进）= J(静默) − J(空广播)",
    "free_value_exclusive": "免费符号（互斥，诊断）= J(静默) − J(免费)", "free_value_progressive": "免费符号（渐进，诊断）= J(静默) − J(免费)",
    "refinement_silent": "精化效应（静默）= J(互斥) − J(渐进)", "refinement_quantized": "精化效应（量化）= J(互斥) − J(渐进)",
    "silent_rule_vs_always_precise": "静默规则对始终精 = J(始终精) − J(互斥·静默)",
    "progressive_rule_vs_always_progressive": "渐进静默规则对始终渐进 = J(始终渐进) − J(渐进·静默)",
    "anchor_vs_working_point": "旧轮廓对工作点（均始终精）= J(STUDY-001 轮廓) − J(工作点)",
}
VERDICT_ZH = {"meaningful net gain": "有意义净收益", "net gain of delta_J not supported": "不支持 δ_J 量级的净收益",
              "net gain of delta_J not supported; net loss": "不支持 δ_J 量级的净收益；净损失", "undecided": "未决",
              "positive": "为正", "negative": "为负", "meaningful, positive": "有意义的正值",
              "meaningful, negative": "有意义的负值", "practically equivalent to zero": "实际等价于零",
              "size not established": "量级未定", "covered": "满足", "condition not covered": "条件未覆盖",
              "equivalent": "等效", "insufficient precision": "检验能力不足"}
ACTION_ZH = {"precise": "精", "fast": "快", "progressive": "渐进", "skipped": "跳帧"}


def _num(value, digits=5, signed=False) -> str:
    if value is None:
        return "—"
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return text.replace("-", "−")


def _interval(entry: dict, digits=5) -> str:
    return f"{_num(entry['mean'], digits, True)} [{_num(entry['low'], digits, True)}, {_num(entry['high'], digits, True)}]"


def _describe(entry: dict) -> str:
    if entry["kind"] == "anchor":
        return f"始终{ACTION_ZH[entry['action']]}"
    switched = ", ".join(f"{ACTION_ZH[a]}×{sum(1 for _, x in entry['actions'] if x == a)}"
                         for a in sorted({x for _, x in entry["actions"]}))
    return f"基于始终{ACTION_ZH[entry['base']]}的查表，前 {entry['k']} 个键改为另一动作（{switched}）"


def tables(results: dict, tuning: dict, opportunity: dict, summary: dict, selection: dict) -> str:
    level = results["level"]
    lines = ["# STUDY-003 结果表", "",
             "本文件由 `tools/run_study3.py tables` 从 `studies/study_003/results.json` 与校准记录生成。"
             "感知耗时为本机墙钟测量（主工况按处理器倍数放大），闭环量均为虚拟时间。", ""]
    wp = selection["working_point"]
    lines += ["## 1　感知：工作点、锚点与直接精路径", "",
              "按预登记权重（六个非暗模糊档位）汇总。失败含传输后误差超过 8 mm 的结果；RMS 与偏差只计非粗差结果。", "",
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
              f"并列 {', '.join(selection['tied'])}。", ""]
    lines += ["## 2　机会统计与主工况", "",
              "始终渐进、静默臂，命名空间 study003-opportunity 的校准回合 0～9；不读闭环代价。q 为上信道的渐进帧中以精化结果上信道的份额。", "",
              "| 工况 | q | 等待 p50 / p90 µs | 精化服务 p50 µs | H2 比值 | 同量级 | 重叠 |", "| --- | ---: | --- | ---: | ---: | --- | --- |"]
    band = opportunity["outcome"]
    for name, entry in opportunity["conditions"].items():
        mark = "**主工况**" if name == band["main"] else ""
        overlap = "是" if name in band["overlapping"] else "否"
        lines.append(f"| {name} {mark} | {entry['in_time_share']:.3f} | {entry['wait_us']['p50']} / {entry['wait_us']['p90']} | "
                     f"{entry['refine_service_us']['p50']} | {entry['h2_ratio']:.2f} | {'是' if entry['h2_same_order'] else '否'} | {overlap} |")
    lines += ["", "## 3　各格的候选族与冻结选择", "",
              f"每格 {tuning['budget']['candidates']} 个候选，校准回合 {len(tuning['episodes'])} 个（命名空间 {tuning['namespace']}）。", "",
              "| 格 | 冻结选择 | 调参平均 J | 族内能力：符号 / 历史 / 渐进就绪 |", "| --- | --- | ---: | --- |"]
    for cell in s3.CELLS:
        entry = tuning["cells"][cell]
        chosen = entry["candidates"][entry["selected"]]
        cap = entry["family_capability"]
        yes = lambda v: "有" if v else "无"
        lines.append(f"| {ARM_ZH[cell]} | {_describe(chosen)} | {chosen['mean_J']:.5f} | {yes(cap['symbol'])} / "
                     f"{yes(cap['history'])} / {yes(cap['readiness'])} |")
    episodes = results["episodes"]
    lines += ["", "## 4　留出闭环代价 J", "",
              f"计划 {episodes['planned']} 个回合，完整 {episodes['complete']} 个。均值与 95% t 区间半宽，越低越好。", "",
              "| 臂 | J | 失败运行 |", "| --- | ---: | ---: |"]
    for arm, entry in results["arms"].items():
        cost = entry["cost"]
        lines.append(f"| {ARM_ZH[arm]} | {cost['mean']:.5f} ± {(cost['high'] - cost['mean']):.5f} | {entry['failed']} |")
    lines += ["", "## 5　主比较", "",
              f"回合级配对差，正值有利于减号后的臂。判读用 Bonferroni 调整后的 {level:.2%} 区间，另列 95% 区间。δ_J = {results['delta_J']}。", "",
              f"| 比较 | 均值 [{level:.2%} 区间] | 95% 区间 | 标签 |", "| --- | --- | --- | --- |"]
    for name in ("V_exclusive", "V_progressive", "I"):
        entry = results["contrasts"][name]
        tags = "、".join(VERDICT_ZH[x] for x in entry["labels"]) or "—"
        lines.append(f"| {CONTRAST_ZH[name]} | {_interval(entry['adjusted'])} | {_interval(entry['nominal'])} | {tags} |")
    lines += ["", "## 6　次要比较（描述性，95% 区间）", "", "| 比较 | 均值 [95% 区间] |", "| --- | --- |"]
    for name, entry in results["contrasts"].items():
        if entry["role"] == "secondary":
            lines.append(f"| {CONTRAST_ZH[name]} | {_interval(entry['nominal'])} |")
    residual = results["decomposition_residual"]
    lines += ["", f"分解核对：每回合内容加占用与 V 之差的最大绝对值，互斥 {residual['exclusive']:.1e}，渐进 {residual['progressive']:.1e}。", ""]
    h, a = results["hypotheses"], results["antecedents"]
    lines += ["## 7　假设判读", "",
              "| 假设 | 判读 | 条件前件 |", "| --- | --- | --- |",
              f"| H2 主 V（互斥） | {VERDICT_ZH[h['H2']['V_exclusive']]} | {VERDICT_ZH[h['H2']['antecedent']]}：机会间隔中位数与快慢耗时差之比 {a['h2_ratio']:.2f} |",
              f"| H2 第二 V（渐进） | {VERDICT_ZH[h['H2']['V_progressive']]} | 同上 |",
              f"| H3 符号 | {VERDICT_ZH[h['H3']['sign']]} | {VERDICT_ZH[h['H3']['antecedent']]}：低增量（感知 {'是' if a['low_increment_perception'] else '否'}，"
              f"留出 {_num(a['heldout_refine_mean_us'], 0)} / {_num(a['heldout_precise_mean_us'], 0)} µs）；重叠 q（机会统计 {a['opportunity_in_time_share']:.3f}，"
              f"留出始终渐进 {_num(a['heldout_in_time_share'], 3)}） |",
              f"| H3 实际意义 | {VERDICT_ZH[h['H3']['size']]} | — |", ""]
    lines += ["## 8　机制与资源账（完整回合的每回合均值）", "",
              "| 臂 | 动作份额 精 / 快 / 渐进 | 上信道：精 / 精化 / 粗 / 未发 | 按时精化 q | 符号改变决定 | 下线精化 CPU µs | 反馈空口 µs | 空闲 µs | 漏拍 | 平均测量龄 µs |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, entry in results["arms"].items():
        m = entry["mechanism"]
        share = m["action_share"]
        sent = {}
        for key, value in m["sent"].items():
            path = key.split("|")[1]
            sent[path] = sent.get(path, 0) + value
        total = sum(sent.values()) or 1
        lines.append(
            f"| {ARM_ZH[arm]} | {share.get('precise', 0):.1%} / {share.get('fast', 0):.1%} / {share.get('progressive', 0):.1%} | "
            f"{sent.get('precise', 0) / total:.1%} / {sent.get('refine', 0) / total:.1%} / {sent.get('fast', 0) / total:.1%} / "
            f"{sent.get('none', 0) / total:.1%} | {_num(m['in_time_share'], 3)} | {m['message_changed_share']:.2%} | "
            f"{m['cpu_us_per_episode'].get('refine_off_air_us', 0):.0f} | {m['ledger_us_per_episode']['feedback']:.0f} | "
            f"{m['ledger_us_per_episode']['idle']:.0f} | {m['counts_per_episode']['missed_ticks']:.1f} | "
            f"{m['metrics'].get('mean_age_us', 0):.0f} |")
    r = results["reconstruction"]
    lines += ["", "## 9　手工重建（单个留出回合）", "",
              f"回合 {r['episode']} 的四个主格原始代价：互斥·静默 {r['costs']['exclusive-silent']:.6f}，互斥·量化 {r['costs']['exclusive-quantized']:.6f}，"
              f"渐进·静默 {r['costs']['progressive-silent']:.6f}，渐进·量化 {r['costs']['progressive-quantized']:.6f}。由此 "
              f"V（互斥）= {_num(r['V_exclusive'], 6, True)}，V（渐进）= {_num(r['V_progressive'], 6, True)}，I = {_num(r['I'], 6, True)}，"
              f"单位与 J 相同（每拍归一化代价）；与分析入口的逐回合值逐位一致：{'是' if all(r['matches'].values()) else '否'}。", ""]
    return "\n".join(lines)


def command_tables(args: argparse.Namespace) -> int:
    results = read_json(Path(args.results))
    text = tables(results, lp.read_gz(s3.TUNING_PATH), read_json(s3.OPPORTUNITY_PATH), read_json(s3.SUMMARY_PATH),
                  read_json(s3.SELECTION_PATH))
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


def same_prefix_trace(protocol: dict, episode: int = 0, group: int = 2) -> dict:
    """A frame whose coarse result goes on the air because the grant comes before its refinement, replayed from
    the same prefix with one hidden background transaction queued just ahead of the frame's request, so that
    the grant comes after the refinement and the refined result goes instead. The leader decides before the
    added arrival: its view is the same in both runs."""
    main = protocol["main_condition"]
    config = s3.config_from_dict(main["config"])
    method = s3.method_from_dict(s3.cell_method("progressive-silent", s3.anchor_policy("progressive"),
                                                main["thresholds_us"]))
    profile = s3.load_profile(s3.PROFILE_PATH)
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
    busy = s3_replace_background(scenario, added)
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


def s3_replace_background(scenario, arrival: tuple):
    from dataclasses import replace
    return replace(scenario, background=tuple(sorted(scenario.background + (arrival,))))


def command_trace(args: argparse.Namespace) -> int:
    protocol = read_json(Path(args.protocol))
    document = same_prefix_trace(protocol, args.episode, args.group)
    write_json(Path(args.out), document)
    a, b = document["runs"]["grant_before_refinement"], document["runs"]["grant_after_refinement"]
    print(f"frame {document['frame']} of group {document['group']}: same view {document['same_view']}; "
          f"without the hidden arrival {a['delivered']}, with it {b['delivered']} -> {args.out}")
    return 0


# --- small replay and the STUDY-001 anchor ---------------------------------------------------------------------

OUTCOME_FIELDS = ("cost", "group_costs", "metrics", "counts", "ledger", "diagnostics")


def command_replay(args: argparse.Namespace) -> int:
    """From scenario generation to the main metric on a few held-out episodes: every frozen arm rerun and its
    outcome compared field by field with the committed record, then V and I of those episodes."""
    protocol_path = Path(args.protocol)
    protocol = read_json(protocol_path)
    by_arm = load_records(protocol, sha256_file(protocol_path), Path(args.heldout))
    first = protocol["heldout"]["episodes"][0]
    episodes = list(range(first, first + args.episodes))
    main = protocol["main_condition"]
    tasks = [s3._task([arm, e], main["config"], protocol["heldout"]["namespace"], main["name"], e,
                      protocol["arms"][arm]["method"], profile=protocol["arms"][arm]["profile"],
                      keep=list(OUTCOME_FIELDS), diagnose=protocol["heldout"]["diagnose"])
             for arm in protocol["arm_order"] for e in episodes]
    started = time.perf_counter()
    runs = s3.run_pool(tasks, args.workers, s3.PROFILES)
    differences = []
    for run in runs:
        arm, episode = run["key"]
        stored = by_arm[arm][episode]
        for field in OUTCOME_FIELDS:
            if run.get(field) != stored.get(field):
                differences.append([arm, episode, field])
    costs = {arm: {r["key"][1]: r["cost"] for r in runs if r["key"][0] == arm} for arm in protocol["arm_order"]}
    values = s3.contrast_values(costs, episodes)
    document = {"protocol_sha256": sha256_file(protocol_path), "episodes": episodes, "runs": len(runs),
                "wall_s": time.perf_counter() - started, "identical": not differences, "differences": differences,
                "V_exclusive": values["V_exclusive"], "V_progressive": values["V_progressive"], "I": values["I"]}
    write_json(Path(args.out), document)
    print(f"replayed {len(runs)} runs of episodes {episodes}: identical to the records {not differences}; "
          f"I = {[round(v, 6) for v in values['I']]} -> {args.out}")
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


def contrasts_figure(results: dict) -> str:
    delta = results["delta_J"]
    def row(name, label, kind, series=0):
        entry = results["contrasts"][name][kind]
        return {"label": label, "mean": entry["mean"], "low": entry["low"], "high": entry["high"], "series": series,
                "tip": f"{CONTRAST_ZH[name]}：{_interval(entry)}"}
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


def mechanism_figure(results: dict) -> str:
    rows = []
    for arm, entry in results["arms"].items():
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
    return svgplot.stacked_bars(rows, title="各臂每帧最终上信道的结果", x_label="占已决定帧的份额",
                                subtitle="完整留出回合的合计；暗帧计入精路径",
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
    out.mkdir(parents=True, exist_ok=True)
    summary, selection = read_json(s3.SUMMARY_PATH), read_json(s3.SELECTION_PATH)
    opportunity = read_json(s3.OPPORTUNITY_PATH)
    band = read_json(s3.PLAN_PATH)["opportunity"]["in_time_band"]
    figures = {"study003_sensing.svg": sensing_figure(summary, selection),
               "study003_opportunity.svg": opportunity_figure(opportunity, band)}
    if Path(args.results).exists():
        results = read_json(Path(args.results))
        figures["study003_contrasts.svg"] = contrasts_figure(results)
        figures["study003_mechanism.svg"] = mechanism_figure(results)
    if Path(args.trace).exists():
        figures["study003_trace.svg"] = trace_figure(read_json(Path(args.trace)))
    for name, text in figures.items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"figures {sorted(figures)} -> {out}")
    return 0


# --- the rehearsal -------------------------------------------------------------------------------------------


def command_dry_run(args: argparse.Namespace) -> int:
    """The held-out stage and its analysis on spare episodes of another namespace, before freezing."""
    tuning, pilot = lp.read_gz(s3.TUNING_PATH), lp.read_gz(s3.PILOT_PATH)
    protocol = s3.build_protocol(tuning, pilot, s3.main_condition(), workers=args.workers, memory_limit_mb=0,
                                 namespace=s3.NAMESPACES["dry_run"], episodes=s3.BUDGET["dry_run_episodes"])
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
    p = commands.add_parser("dry-run", help="rehearse the held-out stage and its analysis on spare episodes")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(s3.RUNS_DIR / "dryrun"))
    p.set_defaults(run=command_dry_run)
    p = commands.add_parser("analyze", help="check the held-out records against the protocol and compute results")
    p.add_argument("--protocol", default=str(s3.PROTOCOL_PATH))
    p.add_argument("--heldout", default=str(s3.HELDOUT_DIR))
    p.add_argument("--out", default=str(RESULTS_PATH))
    p.set_defaults(run=command_analyze)
    p = commands.add_parser("tables", help="render the result tables from results.json")
    p.add_argument("--results", default=str(RESULTS_PATH))
    p.add_argument("--out", default=str(TABLES_PATH))
    p.set_defaults(run=command_tables)
    p = commands.add_parser("figures", help="draw the report's figures")
    p.add_argument("--results", default=str(RESULTS_PATH))
    p.add_argument("--trace", default=str(TRACE_PATH))
    p.add_argument("--out", default=str(FIGURES_DIR))
    p.set_defaults(run=command_figures)
    p = commands.add_parser("trace", help="replay one frame from the same prefix with the grant before and after "
                                          "its refinement")
    p.add_argument("--protocol", default=str(s3.PROTOCOL_PATH))
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--group", type=int, default=2)
    p.add_argument("--out", default=str(TRACE_PATH))
    p.set_defaults(run=command_trace)
    p = commands.add_parser("replay", help="rerun a few held-out episodes from scenario generation to V and I")
    p.add_argument("--protocol", default=str(s3.PROTOCOL_PATH))
    p.add_argument("--heldout", default=str(s3.HELDOUT_DIR))
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(s3.RUNS_DIR / "replay.json"))
    p.set_defaults(run=command_replay)
    p = commands.add_parser("check-anchor", help="rerun STUDY-001's frozen held-out plan with this code")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(ANCHOR_CHECK_PATH))
    p.set_defaults(run=command_check_anchor)
