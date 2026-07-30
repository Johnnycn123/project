# 资源受限的分布式自主系统

这个项目研究室内运输车组共享一条无线信道时，感知节点提前知道队列状态能改善多少闭环跟踪性能。节点也可以在等待发送许可期间继续精化同一帧。两种能力可能相互替代，也可能同时占用其他作业需要的资源。

## 从本地运行

在仓库根目录使用 Python 3.10 或更高版本。以下入口只使用标准库，可离线运行。

```sh
python -B tools/verify.py
python -B tools/run_reference.py examples/two_tick.json
python -B tools/run_replay.py examples/paid_feedback.json --summary
```

第二条命令输出可审查的 JSON。示例中，两拍互斥感知的最优期望损失由无提前反馈的 `5/4` 降到免费知道当前队列时的 `9/8`。允许零额外代价的同帧精化后，两者均为 `9/8`。这是一组有明确假设的解析参考值，车组闭环中的实验结果见下文的研究报告。参数与推导见[两拍输入](examples/two_tick.json)和[研究计划第三节](分布式自主系统研究计划.md)。

需要留存记录时，运行 `python -B tools/run_reference.py examples/two_tick.json --output runs/two_tick.json`。记录含原始输入和包源码的 SHA-256、Python 版本、操作系统及全部损失。相同内容可以安全重试，已有的不同记录会触发错误。换参数或执行环境时使用另一个输出名。Windows 使用同目录重命名发布记录，POSIX 系统使用硬链接，也可直接从标准输出读取 JSON。

第三条命令在共享信道的虚拟时钟上重放付费反馈实验，列出两个控制日历下静默、等长无信息广播和真实队列位三种协议的最优期望损失，以及广播代价、内容收益与净差。去掉 `--summary` 输出完整记录，`--output` 的发布规则同上。记录中每次运行都有编号，例如用 `--run 5-8/exclusive/uninformative/fast/late` 查看该次运行的发送区间、合法动作与控制拍损失。`examples/channel_ab.json` 重放固定帧的信道手算轨迹。设定与结论见[任务书](docs/work/NET-001.md)。

`python -B tools/run_study.py offline --episodes 2` 用本机校准的服务轮廓重放三组车的闭环，打印两个留出回合中四个主格的代价。从校准、调参、冻结到留出分析的全部阶段命令、冻结协议和结论见 [STUDY-001 研究报告](docs/reports/STUDY-001.md)。

`python -B tools/run_study2.py replay` 重跑 STUDY-002 的一个自然抽样决策机会：同一前缀上一次走快路径、一次走精路径，离散记录逐位核对，代价与配对差按跨环境判据核对。`python -B tools/run_study2_revision.py analyze` 由入库的回合记录重算冻结设计、审查后修正的固定前缀重抽和选路契约下的规则族，`tables` 与 `figures` 生成修订后的主表和图。各阶段命令、冻结与修订协议和结论见 [STUDY-002 研究报告](docs/reports/STUDY-002.md)。

`python -B tools/run_study3.py replay --episodes 2` 从场景生成重跑 STUDY-003 补充研究的两个留出回合、全部 12 个臂，逐字段核对入库记录并给出交互差；`analyze --original`、`analyze`、`tables`、`figures` 按协议核对全部输入后，由入库的留出记录再生两轮的结果、表格和图。感知测量、主工况选择、两轮协议和结论见 [STUDY-003 研究报告](docs/reports/STUDY-003.md)。

`python -B tools/run_study4.py replay --episodes 2` 从场景生成重跑 STUDY-004 两个工况、两个动作集校准臂的留出回合，逐字段核对记录；`antecedent-analyze`、`analyze`、`tables`、`figures` 按协议核对全部输入后，由入库记录再生 H2 前件读数、冻结族的期望净价值界、表格和图，`bounds-example` 输出界的可手算例。前件协议、冻结协议和结论见 [STUDY-004 研究报告](docs/reports/STUDY-004.md)。

`python -B tools/run_study5.py analyze` 校验留出与机制记录并重新估计中间预算相对静默和全频的收益。`tables`、`figures` 和 `replay` 生成表图并复查反例。结果、证据与边界见 [STUDY-005 报告](docs/reports/STUDY-005.md)。

## 继续开发

先运行 `python -B tools/resume.py`，按当前阶段打开任务、协议或独立审查证据。

| 工作 | 入口 |
| --- | --- |
| 在新对话中恢复研究背景、判断证据强度 | [研究上下文](docs/context.md) |
| 找到当前任务、负责人、决策与验收记录 | [项目状态](project/state.json) |
| 理解实际的模块、信息边界和下一阶段接口 | [系统架构](docs/architecture.md) |
| 领取工作、提交审查、处理退回、接续交付 | [开发与审查流程](CONTRIBUTING.md) |
| Codex 连续开发与独立验收 | [项目指引](AGENTS.md)、[接管决定](docs/decisions/0008-independent-review.md) |
| 管理分支、工作树、原子提交和 PR | [Git 协作约定](docs/GIT.md) |

研究目标、文献、可证伪假设和实验设计保存在[完整研究计划](分布式自主系统研究计划.md)。后续改变模型语义的决定写入决策记录。构建可安装发行包时，使用[离线发行检查](CONTRIBUTING.md#发行检查)。
