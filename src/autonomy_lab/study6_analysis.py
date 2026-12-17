"""STUDY-006 analysis, tables, figures and replays. Nothing here can change a run: the run digest leaves this module out.

The held-out bundle is accepted only when its manifest, its file and every record agree with the protocol: the
manifest's protocol, code, label and scope; the file with its digest and recomputed content digest; exactly the planned
arms and episodes, each record of the planned method, finished, of finite cost and with a consistent ledger. Anything
else stops the command with status 2 and writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

from . import ladder_profile as lp
from . import stats, svgplot
from . import study3 as s3
from . import study5_analysis as a5
from . import study5_run as r5
from . import study6 as s6
from . import study6_run as r6
from .calibration import derive_seed
from .fleet import make_scenario, run_episode
from .numeric import ordered_sum
from .study import config_from_dict, digest, method_from_dict, read_json, sha256_file, write_json

RESULTS_PATH = s6.STUDY_DIR / "results.json"
TABLES_PATH = s6.STUDY_DIR / "tables.md"
REPLAY_PATH = s6.STUDY_DIR / "replay.json"
FIGURES_DIR = Path("docs") / "reports" / "figures"
OUTCOME_KEYS = ("episode", "status", "cost", "ledger", "counts")
IntegrityError = a5.IntegrityError
LABELS = {"S": "静默 S*", "Q": "付费 Q†", "F": "免费 F*", "N": "空广播 N*", "R": "资源臂 R†",
          "A/fast": "始终快", "A/progressive": "始终渐进", "A/precise": "始终精"}


# --- loading ----------------------------------------------------------------------------------------------------------


def planned(protocol: dict) -> dict:
    first, last = protocol["heldout"]["episodes"]
    episodes = list(range(first, last))
    config = protocol["condition"]["config"]
    frame = len(r5.opportunities(config))
    out = {}
    for arm, spec in protocol["arms"].items():
        feedback = spec["method"]["feedback"]
        out[arm] = {"episodes": episodes, "methods": {e: digest(spec["method"]) for e in episodes}, "heldout": True,
                    "detailed": spec["detailed"], "feedback": None if feedback == "free" else feedback,
                    "free": feedback == "free", "p": (spec["method"].get("calendar") or [0])[-1], "frame": frame}
    return out


def check_record(row: dict, config: dict, plan: dict, arm: str) -> None:
    row.setdefault("opportunity", None)
    a5.check_record(row, config, {**plan, "opportunities": {}}, arm)
    if plan["free"] and row["ledger"]["feedback"]:
        raise IntegrityError(f"{arm} {row['episode']}: the free symbol was charged airtime")


def load_heldout(protocol: dict, protocol_sha: str, directory: Path = r6.HELDOUT_DIR) -> dict:
    label = "heldout"
    manifest_path = directory / f"{label}-manifest.json"
    if not manifest_path.is_file():
        raise IntegrityError(f"no manifest {manifest_path}")
    manifest = read_json(manifest_path)
    plan = planned(protocol)
    scope = {"namespace": protocol["heldout"]["namespace"], "episodes": protocol["heldout"]["episodes"]}
    expected = sum(len(p["episodes"]) for p in plan.values())
    if (manifest.get("protocol_sha256") != protocol_sha or manifest.get("run_sha256") != protocol["inputs"]["run_sha256"]
            or manifest.get("label") != label or any(manifest.get(k) != v for k, v in scope.items())
            or manifest.get("runs") != expected or manifest.get("failed_runs") != 0):
        raise IntegrityError("the manifest does not match the protocol, the code or the planned runs")
    entry = manifest["file"]
    path = directory / f"{label}.json.gz"
    if entry.get("path") != path.name or not path.is_file() or sha256_file(path) != entry["file_sha256"]:
        raise IntegrityError(f"{path} is missing or not the file the manifest lists")
    document = lp.read_gz(path)
    if hashlib.sha256(lp.canonical(document)).hexdigest() != entry["content_sha256"]:
        raise IntegrityError(f"{path} content does not match its digest")
    if (document.get("protocol_sha256"), document.get("run_sha256"), document.get("label")) != (
            protocol_sha, protocol["inputs"]["run_sha256"], label) or any(document.get(k) != v for k, v in scope.items()):
        raise IntegrityError(f"{path} belongs to another protocol, code, label or scope")
    if set(document["arms"]) != set(plan) or set(entry["outcomes_sha256"]) != set(plan):
        raise IntegrityError("the records hold arms outside or missing from the plan")
    out = {}
    config = protocol["condition"]["config"]
    for arm, p in plan.items():
        records = document["arms"][arm]
        if [r.get("episode") for r in records] != p["episodes"]:
            raise IntegrityError(f"{arm} has episodes other than the planned ones")
        for r in records:
            if r.get("method_sha256") != p["methods"][r["episode"]]:
                raise IntegrityError(f"{arm} episode {r['episode']} ran another method")
            check_record(r, config, p, arm)
        if digest([{k: r.get(k) for k in OUTCOME_KEYS} for r in records]) != entry["outcomes_sha256"][arm]:
            raise IntegrityError(f"{arm} outcomes do not match the manifest")
        out[arm] = {r["episode"]: r for r in records}
    return out


# --- statistics -------------------------------------------------------------------------------------------------------


def interval(values, level: float) -> dict:
    return stats.mean_interval(values, level).as_dict()


def bootstrap(values: list, level: float, seed: int, resamples: int) -> dict:
    n = len(values)
    draw = random.Random(seed)
    means = sorted(ordered_sum(values[draw.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    tail = (1 - level) / 2
    return {"low": means[min(int(tail * resamples), resamples - 1)],
            "high": means[min(int((1 - tail) * resamples), resamples - 1)], "resamples": resamples, "level": level}


def engineering_reading(low: float, high: float, delta: float) -> str:
    if low > delta:
        return "above delta_J"
    if high < delta:
        return "below delta_J"
    return "undecided"


def sign_reading(low: float, high: float) -> str:
    if low > 0:
        return "strict improvement supported"
    if high <= 0:
        return "strict improvement excluded"
    return "undecided"


def arm_summary(records: dict, config: dict, detailed: bool) -> dict:
    episodes = sorted(records)
    n = len(episodes)
    rows = [records[e] for e in episodes]
    counts = {k: ordered_sum(r["counts"][k] for r in rows) for k in ("frames", "fast", "precise", "progressive",
                                                                       "skipped_cpu")}
    decided = counts["fast"] + counts["precise"] + counts["progressive"]
    out = {"mean_J": ordered_sum(r["cost"] for r in rows) / n, "J": interval([r["cost"] for r in rows], 0.95),
           "worst_group_J": ordered_sum(r["metrics"]["worst_group_cost"] for r in rows) / n,
           "shares": {k: counts[k] / counts["frames"] for k in ("fast", "precise", "progressive", "skipped_cpu")},
           "progressive_of_decided": counts["progressive"] / decided if decided else None,
           "feedback": a5.feedback_summary(records, config)}
    if detailed:
        off_air = [r["diagnostics"]["cpu"].get("refine_off_air_us", 0) for r in rows]
        busy = [ordered_sum(v for k, v in r["diagnostics"]["cpu"].items() if k.startswith("busy_us|")) for r in rows]
        outcomes: dict = {}
        for r in rows:
            for k, v in r["diagnostics"]["counts"].items():
                if k.startswith("progressive|"):
                    outcomes[k.split("|", 1)[1]] = outcomes.get(k.split("|", 1)[1], 0) + v
        out["processor"] = {"refine_off_air_us_per_episode": ordered_sum(off_air) / n,
                            "busy_us_per_episode": ordered_sum(busy) / n,
                            "off_air_share_of_busy": ordered_sum(off_air) / ordered_sum(busy) if any(busy) else None,
                            "progressive_outcomes": dict(sorted(outcomes.items()))}
    return out


def analyze(protocol: dict, protocol_sha: str, records: dict, antecedent: dict) -> dict:
    first, last = protocol["heldout"]["episodes"]
    episodes = list(range(first, last))
    config = protocol["condition"]["config"]
    cost = lambda arm: [records[arm][e]["cost"] for e in episodes]
    diff = lambda a, b: [x - y for x, y in zip(cost(a), cost(b))]
    delta = protocol["inference"]["primary"]["delta_J"]
    primary_values = diff("S", "Q")
    primary = interval(primary_values, 0.95)
    boot = protocol["inference"]["primary"]["bootstrap"]
    primary["bootstrap"] = bootstrap(primary_values, 0.95, derive_seed(*boot["seed"]), boot["resamples"])
    primary["engineering"] = engineering_reading(primary["low"], primary["high"], delta)
    primary["sign"] = sign_reading(primary["low"], primary["high"])
    primary["bootstrap"]["engineering"] = engineering_reading(primary["bootstrap"]["low"], primary["bootstrap"]["high"],
                                                              delta)
    primary["bootstrap"]["sign"] = sign_reading(primary["bootstrap"]["low"], primary["bootstrap"]["high"])
    primary["h2_judged"] = protocol["antecedent"]["h2_judged"]
    level = 1 - 0.05 / len(r6.SECONDARY)
    secondary = {f"{a} - {b}": interval(diff(a, b), level) for a, b in r6.SECONDARY}
    descriptive = {"S - R": interval(diff("S", "R"), 0.95), "R - Q": interval(diff("R", "Q"), 0.95),
                   "F - Q": interval(diff("F", "Q"), 0.95)}
    budgets = {}
    for b in s6.BUDGETS:
        arm = "Q" if b == protocol["p_dagger"] else f"Q{b}"
        budgets[b] = {"arm": arm, "S - arm": interval(diff("S", arm), 0.95),
                      "airtime_share": a5.feedback_summary(records[arm], config)["airtime_share"]}
    for action in s6.ACTIONS:
        descriptive[f"S - A/{action}"] = interval(diff("S", f"A/{action}"), 0.95)
    ranked = sorted(zip(primary_values, episodes))
    arms = {arm: arm_summary(records[arm], config, protocol["arms"][arm]["detailed"]) for arm in protocol["arm_order"]}
    return {"protocol_sha256": protocol_sha, "run_sha256": protocol["inputs"]["run_sha256"], "episodes": len(episodes),
            "p_dagger": protocol["p_dagger"], "delta_J": delta, "antecedent": protocol["antecedent"],
            "antecedent_detail": {role: {"parts": c["parts"], "verdict": c["antecedent"],
                                         "race_ratio": {k: c["ratio"][k] for k in ("ratio", "low", "high")},
                                         "original_ratio": {k: c["original_ratio"][k] for k in ("ratio", "low", "high")},
                                         "message_gain": {k: c["predictability"]["contrasts"]["message"][k]
                                                          for k in ("mean", "low", "high")},
                                         "crowded_share": {k: c["crowding"]["share"][k] for k in ("mean", "low", "high")}}
                                  for role, c in antecedent["conditions"].items()},
            "primary": primary, "secondary": secondary, "secondary_level": level, "descriptive": descriptive,
            "budgets": budgets, "arms": arms,
            "closest": {"most_favourable": {"episode": ranked[-1][1], "S - Q": ranked[-1][0]},
                        "least_favourable": {"episode": ranked[0][1], "S - Q": ranked[0][0]},
                        "paid_wins": sum(v > 0 for v in primary_values)},
            "leave_one_out": [(ordered_sum(primary_values) - max(primary_values)) / (len(episodes) - 1),
                              (ordered_sum(primary_values) - min(primary_values)) / (len(episodes) - 1)]}


DESCRIPTIVE_ORDER = ("S - R", "R - Q", "F - Q", "S - A/fast", "S - A/progressive", "S - A/precise")


def arm_order(results: dict) -> list[str]:
    """Main arms first, then the other budget winners by p, then the anchors."""
    main = [a for a in ("S", "Q", "F", "N", "R") if a in results["arms"]]
    budgets = [f"Q{b}" for b in s6.BUDGETS if f"Q{b}" in results["arms"]]
    anchors = [f"A/{a}" for a in ("fast", "progressive", "precise") if f"A/{a}" in results["arms"]]
    return main + budgets + anchors


# --- tables -----------------------------------------------------------------------------------------------------------


def _fmt(entry: dict, digits: int = 5) -> str:
    return f"{entry['mean']:+.{digits}f} [{entry['low']:+.{digits}f}, {entry['high']:+.{digits}f}]"


READING_ZH = {"above delta_J": "下限高于 δ_J", "below delta_J": "上限低于 δ_J，排除工程意义的收益", "undecided": "未决",
              "strict improvement supported": "支持严格改善", "strict improvement excluded": "排除严格改善"}
VERDICT_ZH = {"covered": "覆盖", "not covered": "未覆盖", "insufficient precision": "精度不足"}


def render_tables(protocol: dict, results: dict) -> str:
    p = results["primary"]
    lines = ["# STUDY-006 表格", "",
             f"由 `python -B tools/run_study6.py tables` 从[结果](results.json)生成。{results['episodes']} 个留出回合，"
             f"主工况 `{protocol['condition']['name']}`，p† = {results['p_dagger']}，δ_J = {results['delta_J']}。", "",
             "## 1　前件（决策 0010）", "",
             "| 倍数 | 竞赛比值 | 旧比值（描述） | 消息 Brier 增益 | 挤占份额 | 判读 |", "| --- | --- | --- | --- | --- | --- |"]
    for role, a in results["antecedent_detail"].items():
        r, o, m, c = a["race_ratio"], a["original_ratio"], a["message_gain"], a["crowded_share"]
        lines.append(f"| {role} | {r['ratio']:.3f} [{r['low']:.3f}, {r['high']:.3f}] {VERDICT_ZH[a['parts']['ratio']]} | "
                     f"{o['ratio']:.3f} [{o['low']:.3f}, {o['high']:.3f}] | "
                     f"{m['mean']:.5f} [{m['low']:.5f}, {m['high']:.5f}] {VERDICT_ZH[a['parts']['predictability']]} | "
                     f"{c['mean']:.4f} [{c['low']:.4f}, {c['high']:.4f}] {VERDICT_ZH[a['parts']['crowding']]} | "
                     f"{VERDICT_ZH[a['verdict']]} |")
    lines += ["", f"H2 {'可' if p['h2_judged'] else '不'}在 ×32 作条件判断。", "",
              "## 2　主比较", "", "| 量 | 均值与 95% t 区间 | 自助区间 | 相对 δ_J | 相对零 |", "| --- | --- | --- | --- | --- |",
              f"| D = J(S*) − J(Q†) | {_fmt(p)} | [{p['bootstrap']['low']:+.5f}, {p['bootstrap']['high']:+.5f}] | "
              f"{READING_ZH[p['engineering']]} | {READING_ZH[p['sign']]} |", "",
              f"付费在 {results['closest']['paid_wins']} 个回合胜出。最有利于付费的第 {results['closest']['most_favourable']['episode']} 回合 "
              f"D = {results['closest']['most_favourable']['S - Q']:+.5f}；逐个删除回合后的均值范围 "
              f"[{results['leave_one_out'][0]:+.5f}, {results['leave_one_out'][1]:+.5f}]。", "",
              f"## 3　次要量（同时推断，每个区间 {results['secondary_level']:.4f}）", "", "| 差 | 均值与区间 |", "| --- | --- |"]
    names = {"S - F": "S* − F*（免费同内容的族内收益）", "N - Q": "N* − Q†（同空口的内容）", "S - N": "S* − N*（空口与选策）"}
    for a, b in r6.SECONDARY:
        lines.append(f"| {names[f'{a} - {b}']} | {_fmt(results['secondary'][f'{a} - {b}'])} |")
    lines += ["", "## 4　描述性对照（名义 95%）", "", "| 差 | 均值与区间 |", "| --- | --- |"]
    for key in DESCRIPTIVE_ORDER:
        lines.append(f"| {key} | {_fmt(results['descriptive'][key])} |")
    lines += ["", "## 5　各预算的付费赢家", "", "| p | 臂 | J(S*) − J | 实际空口份额 |", "| --- | --- | --- | ---: |"]
    for b in s6.BUDGETS:
        entry = results["budgets"][b]
        lines.append(f"| {b} | {entry['arm']} | {_fmt(entry['S - arm'])} | {entry['airtime_share']:.4f} |")
    lines += ["", "## 6　各臂的动作与处理器", "",
              "| 臂 | 平均 J | 快 | 精 | 渐进 | 跳帧 | 精化离空口占忙碌 | 反馈空口份额 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in arm_order(results):
        a = results["arms"][arm]
        share = a["shares"]
        off = a.get("processor", {}).get("off_air_share_of_busy")
        lines.append(f"| {LABELS.get(arm, arm)} | {a['mean_J']:.5f} | {share['fast']:.3f} | {share['precise']:.3f} | "
                     f"{share['progressive']:.3f} | {share['skipped_cpu']:.3f} | {'—' if off is None else f'{off:.3f}'} | "
                     f"{a['feedback']['airtime_share']:.4f} |")
    return "\n".join(lines) + "\n"


# --- figures ----------------------------------------------------------------------------------------------------------


def contrast_figure(results: dict) -> str:
    rows = [{"label": "D = S* − Q†（主量）", "series": 0, **{k: results["primary"][k] for k in ("mean", "low", "high")},
             "tip": f"95%：{_fmt(results['primary'])}"}]
    names = {"S - F": "S* − F*", "N - Q": "N* − Q†", "S - N": "S* − N*"}
    for a, b in r6.SECONDARY:
        key, entry = f"{a} - {b}", results["secondary"][f"{a} - {b}"]
        rows.append({"label": f"{names[key]}（次要）", "series": 1, **{k: entry[k] for k in ("mean", "low", "high")},
                     "tip": f"{results['secondary_level']:.4f}：{_fmt(entry)}"})
    for key in ("S - R", "R - Q", "F - Q"):
        entry = results["descriptive"][key]
        rows.append({"label": f"{key}（描述）", "series": 2, **{k: entry[k] for k in ("mean", "low", "high")},
                     "tip": f"95%：{_fmt(entry)}"})
    return svgplot.interval_panels([{"title": "×32 留出回合的配对差", "rows": rows}],
                                   title="精化挤占时付费反馈相对静默的净收益",
                                   subtitle=f"正值有利于减号后的臂；阴影为 ±δ_J = ±{results['delta_J']}；{results['episodes']} 个留出回合",
                                   x_label="J 的配对差", band=results["delta_J"],
                                   legend=[(0, "主量"), (1, "次要"), (2, "描述")], columns=1)


def budget_figure(results: dict) -> str:
    points = [{"x": 0.0, "y": 0.0, "tip": "静默 S*"}]
    for b in sorted(s6.BUDGETS, key=s6.p_value):
        entry = results["budgets"][b]
        e = entry["S - arm"]
        points.append({"x": entry["airtime_share"], "y": e["mean"], "emphasis": b == results["p_dagger"],
                       "label": "p†" if b == results["p_dagger"] else "",
                       "tip": f"p = {b}：J(S*) − J = {_fmt(e)}，空口 {entry['airtime_share']:.4f}"})
    lows = [{"x": entry["airtime_share"], "y": entry["S - arm"]["low"], "tip": f"p = {b} 下限"}
            for b, entry in results["budgets"].items()]
    highs = [{"x": entry["airtime_share"], "y": entry["S - arm"]["high"], "tip": f"p = {b} 上限"}
             for b, entry in results["budgets"].items()]
    return svgplot.xy_panels([{"title": "各预算的付费赢家", "x_label": "实际反馈空口份额", "y_label": "J(S*) − J（正值有利）",
                               "series": [{"series": 0, "line": True, "points": points},
                                          {"series": 1, "line": False, "points": lows + highs}]}],
                             title="反馈预算与净收益（×32）", subtitle="每个预算独立校准；空心点为名义 95% 区间端点",
                             legend=[(0, "均值"), (1, "区间端点")], columns=1)


def action_figure(results: dict) -> str:
    rows = []
    for arm in arm_order(results):
        share = results["arms"][arm]["shares"]
        values = [share["fast"], share["progressive"], share["precise"], share["skipped_cpu"]]
        rows.append({"label": LABELS.get(arm, arm), "values": values,
                     "tips": [f"{name} {v:.3f}" for name, v in zip(("快", "渐进", "精", "跳帧"), values)]})
    return svgplot.stacked_bars(rows, title="各臂的动作构成（×32，计全部帧）", subtitle="暗帧强制精路径；跳帧为处理器积压满一周期时丢弃",
                                categories=[(0, "快"), (1, "渐进"), (2, "精"), (3, "跳帧")], x_label="帧的份额")


# --- commands ---------------------------------------------------------------------------------------------------------


def load_all() -> tuple[dict, str, dict, dict]:
    protocol, sha = r6.load_protocol(require_commit=False)
    a5.check_inputs(protocol)
    return protocol, sha, load_heldout(protocol, sha), read_json(s6.ANTECEDENT_PATH)


def command_analyze(args: argparse.Namespace) -> int:
    try:
        protocol, sha, records, antecedent = load_all()
    except IntegrityError as error:
        print(f"refused: {error}")
        return 2
    results = analyze(protocol, sha, records, antecedent)
    write_json(RESULTS_PATH, results)
    p = results["primary"]
    print(f"D = J(S) - J(Q) {_fmt(p)}: {p['engineering']}, {p['sign']}; bootstrap [{p['bootstrap']['low']:+.5f}, "
          f"{p['bootstrap']['high']:+.5f}] -> {RESULTS_PATH}")
    return 0


def command_tables(args: argparse.Namespace) -> int:
    protocol, _ = r6.load_protocol(require_commit=False)
    TABLES_PATH.write_text(render_tables(protocol, read_json(RESULTS_PATH)), encoding="utf-8", newline="\n")
    print(f"tables -> {TABLES_PATH}")
    return 0


def command_figures(args: argparse.Namespace) -> int:
    results = read_json(RESULTS_PATH)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, render in (("study006_contrasts", contrast_figure), ("study006_budgets", budget_figure),
                         ("study006_actions", action_figure)):
        path = FIGURES_DIR / f"{name}.svg"
        path.write_text(render(results), encoding="utf-8", newline="\n")
        print(f"figure -> {path}")
    return 0


def command_replay(args: argparse.Namespace) -> int:
    """Rerun whole held-out episodes of the main arms from scenario generation and compare with the records: the first
    episodes and the one most favourable to paid feedback."""
    protocol, sha, records, _ = load_all()
    results = read_json(RESULTS_PATH)
    if results["protocol_sha256"] != sha:
        raise IntegrityError("the results are not of the frozen protocol")
    first = protocol["heldout"]["episodes"][0]
    episodes = sorted(set(range(first, first + args.episodes)) | {results["closest"]["most_favourable"]["episode"]})
    profile = s3.load_profile(s6.PROFILE_PATH)
    config = config_from_dict(protocol["condition"]["config"])
    compared, same, rows = 0, 0, []
    for arm in ("S", "Q", "F", "N", "R"):
        spec = protocol["arms"][arm]
        for e in episodes:
            scenario = make_scenario(config, protocol["heldout"]["namespace"], protocol["condition"]["name"], e)
            result = run_episode(config, scenario, method_from_dict(spec["method"]), profile, diagnose=spec["detailed"],
                                 feedback_log=spec["method"]["feedback"] != "silent")
            record = records[arm][e]
            ok = (result.cost == record["cost"] and list(result.group_costs) == record["group_costs"]
                  and result.counts == record["counts"] and result.ledger == record["ledger"]
                  and result.metrics == record["metrics"] and result.feedback_log == record["feedback_log"]
                  and digest(result.diagnostics) == digest(record["diagnostics"]))
            compared += 1
            same += ok
            rows.append({"arm": arm, "episode": e, "cost": result.cost, "identical": ok})
    document = {"protocol_sha256": sha, "episodes": episodes,
                "most_favourable_episode": results["closest"]["most_favourable"]["episode"],
                "compared": compared, "identical": same, "rows": rows, "run_sha256": s6.run_digest()}
    write_json(REPLAY_PATH, document)
    print(f"replayed {compared} runs of episodes {episodes}: {same} identical -> {REPLAY_PATH}")
    return 0 if same == compared else 1


def register(commands) -> None:
    for name, handler, text in (("analyze", command_analyze, "check the held-out bundle and write the results"),
                                ("tables", command_tables, "render the tables from the results"),
                                ("figures", command_figures, "render the figures from the results")):
        commands.add_parser(name, help=text).set_defaults(run=handler)
    parser = commands.add_parser("replay", help="rerun held-out episodes of the main arms and compare")
    parser.add_argument("--episodes", type=int, default=2)
    parser.set_defaults(run=command_replay)
