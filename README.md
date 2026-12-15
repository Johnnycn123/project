**简体中文**　·　[English](README.en.md)

![三组室内运输车通过同一条无线信道交换队列信息，橙色区域标出感知范围](docs/assets/shared-channel.png)

# 共享信道下的多车协同控制

*Cooperative robot control over a shared channel*

**提前知道信道有多忙，值得占用信道去问吗？**

三组运输车共享一条无线信道。引导车可以马上发出粗略位置，也可以趁排队时继续算，给跟随车更精确的位置。提前知道队列状态有助于选路，但广播本身也会让测量晚到。这个项目用可重放的 Python 仿真，测量两种效应合起来如何改变跟踪误差和控制代价。

[交互式回放](#交互式回放) · [运行示例](#运行示例) · [研究结果](#研究结果) · [系统架构](docs/architecture.md) · [完整研究计划](分布式自主系统研究计划.md) · [持续集成](https://github.com/Johnnycn123/shared-channel-robot-control/actions/workflows/verify.yml)

## 交互式回放

[![三维回放界面：三组车辆、正在发送的无线帧、仲裁器队列、对照两种运行的时间线和事件日志](docs/assets/replay.png)](https://johnnycn123.github.io/shared-channel-robot-control/showcase/?t=190.42&run=quantized&view=iso&group=1&play=0)

在浏览器里逐帧回放 [STUDY-001](docs/reports/STUDY-001.md) 第 7 节追踪的那一回合（突发流量、留出回合 0），对照静默和量化反馈两种运行。车辆的纵向运动、每个无线帧和每个控制拍都取自模拟器记录，导出脚本会先核对记录与报告入库的轨迹摘录逐条一致。图中是量化反馈运行的 190.42 ms：第 18 帧正从引导车发往跟随车，比静默运行晚到 7.04 ms。界面为英文，请用桌面浏览器打开。

[打开回放](https://johnnycn123.github.io/shared-channel-robot-control/showcase/) · [实现与复跑说明](https://github.com/Johnnycn123/shared-channel-robot-control/blob/main/showcase/README.md)

## 运行示例

使用 **Python 3.10+**，从 Git 仓库根目录运行。示例和测试仅依赖标准库，可离线执行。

```sh
python -B tools/run_replay.py examples/paid_feedback.json --summary
```

只改第二个控制时刻，反馈的净收益就可能变号。下表是命令输出中的 `net_gain`，等于静默时的期望损失减去广播队列信息时的期望损失。正数表示广播有益。

| 控制时刻 | 快、精路径二选一 | 允许同帧渐进精化 |
| :--- | ---: | ---: |
| 5 µs 和 8 µs | **−1/4** | −3/8 |
| 5 µs 和 10 µs | **+1/8** | 0 |

在晚许可情形中，广播把测量送达时刻从 8 µs 推迟到 10 µs。第二拍在 8 µs 时，跟随车错过了这帧测量。第二拍在 10 µs 时，跟随车刚好能用上它。这个两拍算例的时序与假设见 [NET-001](docs/work/NET-001.md)。

<details markdown="1">
<summary><strong>追踪一帧测量，或算出免费反馈的价值</strong></summary>

下面的轨迹使用等长、无信息的广播来隔离信道占用的影响。查看输出中的 `events`，可以看到测量帧 `obs` 在第 8 微秒开始发送，第 10 微秒交付。

```sh
python -B tools/run_replay.py examples/paid_feedback.json --run 5-8/exclusive/uninformative/fast/late
python -B tools/run_replay.py examples/channel_ab.json --summary
```

去掉 `--summary` 可查看完整记录。作为对照，假定队列信息即时、免费，运行下面的解析基准。

```sh
python -B tools/run_reference.py examples/two_tick.json
```

快、精路径互斥时，提前反馈使最优期望损失从 `5/4` 降到 `9/8`。同帧精化无额外代价时，两种信息条件下的损失都是 `9/8`。可对照[输入参数](examples/two_tick.json)、[解析计算](src/autonomy_lab/reference.py)和[独立枚举](src/autonomy_lab/enumeration.py)。

加上 `--output runs/two_tick.json` 可保存带输入和源码指纹的结果。重复写入相同内容是安全的，内容不同时请换文件名。Windows 用同目录重命名保存结果，POSIX 系统需要文件系统支持硬链接。也可直接读取标准输出。

</details>

## 研究结果

四项研究从单次感知决策推进到多车闭环。报告给出适用条件和复现方法，复核记录说明如何检查结论。

| 报告 | 在所测条件下观察到什么 | 复核 |
| :--- | :--- | :--- |
| [01 · 多车闭环](docs/reports/STUDY-001.md) | 600 个独立回合中，四个主要对照组始终选精路径。广播占用 3.84% 的信道时间，使控制代价上升。 | [记录](docs/reviews/STUDY-001.json) |
| [02 · 动作选择](docs/reports/STUDY-002.md) | 个别轨迹上快路径更好，但按选路时可见的信息分组后，12 个分组中精路径的平均代价都更低。 | [记录](docs/reviews/STUDY-002.json) |
| [03 · 渐进精化](docs/reports/STUDY-003.md) | 补充研究中，精化对反馈收益的影响落在预设等效范围内。区间跨零，方向仍未确定。 | [记录](docs/reviews/STUDY-003.json) |
| [04 · 高负载](docs/reports/STUDY-004.md) | 在两种处理速度和两种动作集下，所测策略族的净收益上界均低于预设工程阈值 `0.05`。 | [记录](docs/reviews/STUDY-004.json) |

**审查中**　[05 · 反馈预算](docs/reports/STUDY-005.md)：预选的 1/8 发送预算把广播占用从 3.84% 降到 0.48%，比每次广播好，但仍不如始终静默。独立验收进行中，见[任务书](docs/work/STUDY-005.md)。

<details markdown="1">
<summary><strong>逐项重放实验和再生图表</strong></summary>

```sh
python -B tools/run_study.py offline --episodes 2
python -B tools/run_study2.py replay
python -B tools/run_study3.py replay --episodes 2
python -B tools/run_study4.py replay --episodes 2
python -B tools/run_study5.py replay
```

第一条打印三组车的闭环代价。第二条从同一决策前缀分别走快、精路径。后三条重放留出回合，并逐字段核对保存的记录。

- **STUDY-002**　用 `python -B tools/run_study2_revision.py analyze` 重算修订结果。
- **STUDY-003**　用 `python -B tools/run_study3.py analyze` 重算补充研究，加 `--original` 可查看原设计。
- **STUDY-004**　用 `python -B tools/run_study4.py analyze` 重算策略族的界。换用 `antecedent-analyze` 检查条件，或用 `bounds-example` 查看手算例。
- **STUDY-005**　用 `python -B tools/run_study5.py analyze` 重算发送预算的比较与单机会边际，`python -B tools/study5_budget.py check` 先核对冻结输入。
- 将上述分析命令中的 `analyze` 分别换成 `tables` 或 `figures`，可再生表格或图。

</details>

## 验证与开发

```sh
python -B tools/verify.py
```

- **研究依据**　[研究上下文](docs/context.md) · [反馈预算决策](docs/decisions/0007-feedback-budget.md) · [任务与验收状态](project/state.json)
- **参与开发**　[贡献流程](https://github.com/Johnnycn123/shared-channel-robot-control/blob/main/CONTRIBUTING.md) · [Git 协作](docs/GIT.md) · [离线发行检查](https://github.com/Johnnycn123/shared-channel-robot-control/blob/main/CONTRIBUTING.md#发行检查)
- **协作指引**　[Claude](CLAUDE.md)（[决策 0009](docs/decisions/0009-claude-takeover.md)）· [Codex（历史）](AGENTS.md)
