"""Old-against-new tables of the STUDY-001 implementation corrections, rendered from the stored files.

Run from the repository root after the corrected reruns (see docs/reports/STUDY-001.md, section 6):
python -B studies/study_001/corrected/render_tables.py [output]
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "studies" / "study_001"
CORRECTED = STUDY / "corrected"
CONDITIONS = ("light", "periodic", "poisson", "bursty", "saturated", "slow_cpu")
VERDICTS = {"meaningful gain": "有意义收益", "meaningful loss": "有意义损失", "equivalent within delta_J": "等效",
            "gain below or near delta_J": "收益不足 δ_J", "loss below or near delta_J": "损失不足 δ_J",
            "undetermined": "未定", "incomplete": "不完整"}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def signed(value: float, digits: int = 4) -> str:
    return f"{value:+.{digits}f}".replace("-", "−")


def magnitude(value: float) -> str:
    return f"{value:.4f}" if value == 0 or value >= 1e-4 else f"{value:.1e}"


def interval(entry: dict) -> str:
    return f"{signed(entry['mean'])} [{signed(entry['low'])}, {signed(entry['high'])}]"


def tuning_table(comparison: dict) -> list[str]:
    arms = comparison["arms"]
    changed = {k: v for k, v in arms.items() if v["candidates_changed"]}
    lines = [f"**调参**（校准回合 0～7，{len(arms)} 个工况 × 臂；候选代价有变化的 {len(changed)} 个，所选设定改变的 "
             f"{sum(v['chosen']['old'] != v['chosen']['new'] for v in arms.values())} 个。差距为离开精路径的最佳规则减去"
             f"最佳始终精路径规则，正值表示始终精路径仍更好）", "",
             "| 工况 / 臂 | 所选（原 → 纠正） | 所选代价 | 最佳其他规则的差距 | 变化的候选 | 最大变化 | 排名变化 |",
             "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for name in sorted(changed, key=lambda k: (CONDITIONS.index(k.split("/")[0]), k)):
        row = changed[name]
        other = row["best_other"]
        lines.append(f"| {name} | {row['chosen']['old']} → {row['chosen']['new']} | "
                     f"{row['chosen_cost']['old']:.4f} → {row['chosen_cost']['new']:.4f} | "
                     f"{signed(other['old']['gap'])} → {signed(other['new']['gap'])} | {row['candidates_changed']} | "
                     f"{magnitude(row['max_abs_delta'])} | {'是' if row['ranking_changed'] else '否'} |")
    return lines


def heldout_tables(comparison: dict) -> list[str]:
    runs = comparison["runs_by_arm"]
    lines = [f"**留出计划在纠正后重跑**（{comparison['runs']} 次运行，失败 {comparison['failed_runs']} 次；只列有变化的工况 × 臂，"
             f"其余逐次运行的代价、指标、计数和资源账都与原记录相同）", "",
             "| 工况 / 臂 | 变化的回合 | 平均 ΔJ | 最大 \\|ΔJ\\| | 计数变化（合计） |", "| --- | ---: | ---: | ---: | --- |"]
    for name in sorted(runs, key=lambda k: (CONDITIONS.index(k.split("/")[0]), k)):
        entry = runs[name]
        if not entry["changed_runs"]:
            continue
        counts = "，".join(f"{k} {signed(v, 0)}" for k, v in sorted(entry["count_changes"].items()) if v)
        lines.append(f"| {name} | {entry['changed_runs']}/{entry['runs']} | {signed(entry['mean_delta_J'], 5)} | "
                     f"{entry['max_abs_delta_J']:.5f} | {counts} |")
    lines += ["", "**四个主格与主比较**（原实现 → 纠正后；J 为均值，对照为均值与 95% t 区间）", "",
              "| 工况 | J 互斥·静默 | J 互斥·量化 | V（互斥） | 判读 | 交互差 |", "| --- | ---: | ---: | --- | --- | --- |"]
    for condition in CONDITIONS:
        entry = comparison["conditions"][condition]
        arms, contrasts = entry["arms"], entry["contrasts"]
        v, i = contrasts["V_exclusive"], contrasts["interaction"]
        same = v["old"] == v["new"]
        lines.append(f"| {condition} | {arms['r0_silent']['old']['mean']:.4f} → {arms['r0_silent']['new']['mean']:.4f} | "
                     f"{arms['r0_quantized']['old']['mean']:.4f} → {arms['r0_quantized']['new']['mean']:.4f} | "
                     + (f"{interval(v['old'])}，不变" if same else f"{interval(v['old'])} → {interval(v['new'])}")
                     + f" | {VERDICTS[v['old']['verdict']]} → {VERDICTS[v['new']['verdict']]} | "
                     f"{signed(i['old']['mean'])} → {signed(i['new']['mean'])} |")
    lines += ["", "**受影响的次要对照**（原实现 → 纠正后，均值与 95% t 区间）", "",
              "| 工况 | 对照 | 原实现 | 纠正后 |", "| --- | --- | --- | --- |"]
    for condition in CONDITIONS:
        for name, entry in comparison["conditions"][condition]["contrasts"].items():
            if entry["old"] != entry["new"] and name not in ("V_exclusive", "V_progressive", "interaction"):
                lines.append(f"| {condition} | {name} | {interval(entry['old'])} | {interval(entry['new'])} |")
    return lines


def pilot_table(old: dict, new: dict) -> list[str]:
    lines = ["**验证回合**（冻结的臂，校准回合 1000～1031；所需回合数按冻结规则重算，上限 1000）", "",
             "| 工况 | 主比较最大标准差 | 所需回合 | 可关闭反馈时的选择 |", "| --- | ---: | ---: | --- |"]
    for condition in CONDITIONS:
        sd = {side: max(doc["summary"][condition]["contrasts"][n]["sd"] for n in ("V_exclusive", "V_progressive", "interaction"))
              for side, doc in (("old", old), ("new", new))}
        need = {side: doc["summary"][condition]["episodes_for_half_width"] for side, doc in (("old", old), ("new", new))}
        choice = {side: "静默" if doc["summary"][condition]["arm_means"]["r0_silent"] <= doc["summary"][condition]["arm_means"]["r0_quantized"]
                  else "量化反馈" for side, doc in (("old", old), ("new", new))}
        lines.append(f"| {condition} | {sd['old']:.4f} → {sd['new']:.4f} | {need['old']} → {need['new']} | "
                     f"{choice['old']} → {choice['new']} |")
    return lines


def exploration_tables(old_sweep: dict, new_sweep: dict, old_mix: dict, new_mix: dict) -> list[str]:
    lines = ["**探索性检验**（原实现 → 纠正后）", "", "| 检验 | 始终快 | 始终精 | 始终渐进 | 免费队列价值（互斥 / 渐进） |",
             "| --- | ---: | ---: | ---: | --- |"]
    for scale in sorted(old_sweep["summary"], key=float):
        a, b = old_sweep["summary"][scale], new_sweep["summary"][scale]
        lines.append(f"| 计算耗时 ×{float(scale):g} | {a['always']['always_fast']:.3f} → {b['always']['always_fast']:.3f} | "
                     f"{a['always']['always_precise']:.3f} → {b['always']['always_precise']:.3f} | "
                     f"{a['always']['always_progressive']:.3f} → {b['always']['always_progressive']:.3f} | "
                     f"{signed(b['exclusive']['free_queue_value']['mean'])} / {signed(b['progressive']['free_queue_value']['mean'])} |")
    for mix in old_mix["summary"]:
        a, b = old_mix["summary"][mix], new_mix["summary"][mix]
        lines.append(f"| 光照：{mix} | {a['always']['always_fast']:.3f} → {b['always']['always_fast']:.3f} | "
                     f"{a['always']['always_precise']:.3f} → {b['always']['always_precise']:.3f} | "
                     f"{a['always']['always_progressive']:.3f} → {b['always']['always_progressive']:.3f} | "
                     f"{signed(b['exclusive']['free_queue_value']['mean'])} / {signed(b['progressive']['free_queue_value']['mean'])} |")
    return lines


def image_table(old: dict, new: dict) -> list[str]:
    def summary(document):
        rows = document["rows"]
        j = [r["image_cost"] - r["replay_cost"] for r in rows]
        by = {}
        for r in rows:
            by.setdefault((r["condition"], r["episode"]), {})[r["arm"]] = r
        v = [(a["r0_silent"]["image_cost"] - a["r0_quantized"]["image_cost"])
             - (a["r0_silent"]["replay_cost"] - a["r0_quantized"]["replay_cost"]) for a in by.values()]
        return len(rows), sum(j) / len(j), min(j), max(j), sum(v) / len(v), max(abs(x) for x in v)
    a, b = summary(old), summary(new)
    return ["**图像保真度抽样**（六个工况的留出回合 0～2，四个主格；图像保真度减回放保真度）", "",
            "| 版本 | 运行对 | 平均 ΔJ | ΔJ 范围 | V 的平均差 | V 的最大差 |", "| --- | ---: | ---: | --- | ---: | ---: |",
            f"| 原实现 | {a[0]} | {signed(a[1])} | {signed(a[2])} 至 {signed(a[3])} | {signed(a[4])} | {a[5]:.4f} |",
            f"| 纠正后 | {b[0]} | {signed(b[1])} | {signed(b[2])} 至 {signed(b[3])} | {signed(b[4])} | {b[5]:.4f} |"]


def flip_table(flip: dict) -> list[str]:
    lines = ["**单次决定的动作反事实**（slow_cpu 诊断场景，组 1 第 70 帧；四次运行的本地视图相同："
             f"{'是' if flip['same_local_view_in_all_runs'] else '否'}）", "",
             "| 背景 | J(快) − J(精)，审查所用实现 | 纠正后 |", "| --- | ---: | ---: |"]
    for name, entry in flip["summary"].items():
        lines.append(f"| {name} | {signed(entry['reviewed_on_4b8ad62'], 8)} | {signed(entry['J_fast_minus_J_precise'], 8)} |")
    return lines


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else CORRECTED / "tables.md"
    lines = tuning_table(load(CORRECTED / "tuning_comparison.json")) + [""]
    lines += heldout_tables(load(CORRECTED / "heldout_comparison.json")) + [""]
    lines += pilot_table(load(STUDY / "pilot.json"), load(CORRECTED / "pilot.json")) + [""]
    lines += exploration_tables(load(STUDY / "exploration" / "cpu_scale_sweep.json"), load(CORRECTED / "cpu_scale_sweep.json"),
                                load(STUDY / "exploration" / "sensing_mix.json"), load(CORRECTED / "sensing_mix.json")) + [""]
    lines += image_table(load(STUDY / "validation" / "image_fidelity.json"), load(CORRECTED / "image_fidelity.json")) + [""]
    lines += flip_table(load(STUDY / "exploration" / "action_flip.json"))
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"tables -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
