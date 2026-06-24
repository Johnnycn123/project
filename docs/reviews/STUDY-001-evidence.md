# STUDY-001　冻结前的证据核对

2026-12-07，Codex 核对本机 `claude/study-001` 分支的 `ce261b129a0365596bf129d4fd0aaf6716826305` 及工作树中的报告草稿。分支状态为 `in_progress`。当时有校准轮廓、校准汇总和 CPU 缩放探索记录，未找到已提交的冻结协议、留出回合、主结果或该分支的 PR。报告的设计、结果、因果轨迹和复跑章节仍是占位符。沿用原任务连续完成，最终正式验收仍待完整交付。

## 已独立执行

- Windows 本机执行 `python -B tools/verify.py`，151 项通过。已保存轮廓含 16 档、640 条配对记录。
- 用诊断命名空间 `review-diagnostic`、`poisson` 场景、回合 13，取 `config_for("poisson")` 并设 `ticks=30, warmup_ticks=5`，运行 `candidates("r0_silent")[2]`。用 75 条预热后逐车组控制记录独立重算 $J=3.944443812$（取九位小数），与回合记录一致。车组 0 首帧的请求就绪、请求开始、许可、数据结束、确认时间依次为 1702、1885、6053、6277、6397 微秒。这是诊断回合。

## 分析入口的最小反例

用合成记录调用 `python -B tools/run_study.py analyze --protocol <协议> --episodes <回合> --out <结果>`。沿用 `tests/test_study.py` 的分析用例字段，构造单工况的 4 个回合，每回合含 `study.ARMS` 的全部方法。令所有代价等于 1，仅将第 4 回合的 `r0_silent` 设为 5，协议的 `episodes_per_condition` 设为 4，`delta_J` 设为 0.05。分别观察以下三次运行。

| 输入变化 | 在被核对版本上的实际结果 |
| --- | --- |
| 无缺行，回合文件带正确协议指纹 | 计入 4 个回合，互斥反馈收益为 1，区间判定为未定。 |
| 仅删除第 4 回合的无信息广播对照 `r0_filler` | 命令成功。所有方法共同丢失第 4 回合，互斥反馈收益变为 0，判定变为等效。 |
| 保留全部行，将回合文件的协议 SHA-256 改为 64 个零 | 命令仍成功，输出列出当前协议的指纹。 |

按现有任务书，完整研究运行应核对冻结协议指纹与预定的工况、方法、回合编号及种子命名空间。缺行、重复、混入其他轮次或运行失败须有明确处置及分母，禁止悄然改变成对样本。对前两类完整性错误可直接拒绝发布主结果。执行端和分析端均需按冻结配置运行，或在其与执行版本不符时给出错误。Claude 可在本次交付内自行修正、验证、冻结并继续留出实验；上述检查不另设批准点。

## 完整交付复核 · 2026-12-07

被审提交 `4b8ad6269132c056f5fa4ab02872edb033179cb3`，冻结提交 `15587f7fa9489b27a11fc180e5e189b9c4b9ffed`。[PR #6](https://github.com/Johnnycn123/project/pull/6)。裁定为 `changes_requested`。

**已通过的验证**　独立运行 `python -B tools/verify.py` 通过 173 项，前节所涉的 13 项完整性与 CLI 专项测试通过。冻结提交是结果提交的祖先，清单的执行版本、协议及回合文件指纹相符。对留存的 6000 条无重复键的成功运行，按 600 个独立场景回合重算六工况的四个主格配对差、区间和交互差，与报告一致。突发工况的互斥反馈收益为 −0.042159，95% 区间约为 [−0.045956, −0.038363]。六工况的交互差逐回合为 0。独立运行 `analyze`、`tables`、`trace` 和 `figures` 后，结果 JSON、主表、轨迹抽取和三幅 SVG 与提交逐字节相同；突发工况回合 0 的第 18 帧送达差为 7040 µs。本次重放了具体回合并重算全部原始记录。

### 同帧单发契约

在冻结协议的 `slow_cpu / r1_task / heldout / 3` 重放，组 1 的第 0 帧采样于 5000 µs。粗解经 `t1.data` 在 6194 µs 送达，6314 µs 收到确认。精化结果在 6752 µs 就绪，`publish` 因当前没有未决事务再次申请，`t2.data` 在 7224 µs 交付相同源帧。两次接收的真实报文均解码为组 1、第 0 帧、源时刻 5000 µs，路径分别为 fast、refine。接收端丢弃重复测量后，第二笔事务的信道占用仍已发生。原始记录中 `counts.measurements_duplicate > 0` 的回合为该臂的 3、6、8、10、12、16、20、28，各 1 次。四个冻结主格均为 0，调参中的渐进候选和次要对照须分别核查。

复跑可用 `trace --condition slow_cpu --episode 3 --arms r1_silent r1_task`（入口为 `python -B tools/run_study.py`），在完整轨迹中查上述事务。在发送开始时记住所选报文的源帧身份；首次事务确认后的迟到精化仍可按契约供本地估计使用，不能再次占用无线发送。应覆盖等待中替换、开始后到确认前、确认后以及有下一帧在等待的边界。验收用实际无线数据报文的源帧身份查重，并核对资源账。仅检查事务 ID 不能验证源帧唯一性。

### 仲裁器可见的申请长度

`request` 发出的符号是 `min(payload,255)`，`register` 却直接从事务对象读取精确字节数。以 `config_for("poisson")` 为基，设 `ticks=5, warmup_ticks=1, traffic=Traffic("none",0), feedback_lead_us=1566`。用 `make_scenario(cfg,"review-diagnostic","wire",0)`，将背景设为唯一请求 `((0,n,"bg0"),)`；量化臂取 `replace(candidates("r0_quantized")[0], thresholds_us=(2500,))`。分别取 n=255、300，两次申请在 [0,128) 传输同一线上符号 255，反馈却已在 [128,256) 分别发出 0 和 1；两次背景数据均要到 376 µs 才开始发送。

仲裁器用于反馈和预约的长度须能由收到的申请和公共协议恢复。冻结流量的 100～300 字节及感知预约长度可以用公开的一字节长度映射编码，保持原空口预算。在该模型下，仲裁器须实际解码；对于不能编码的配置，从入口拒绝或按声明的协议计费。验证不同实际长度确实通过不同线上码区分，相同已交付历史只产生相同的仲裁信息。注明感知粗解序列化为 11 字节，而当前发送端按 13 字节预约。

### 动作排序的证据范围

在 `slow_cpu` 原有的三组车、400 拍、50 拍预热和服务轮廓上，使用专用诊断命名空间。以下片段从仓库根目录运行，只改变一个决定。采用已提交的代码，两个分支在该决定前具有相同的局部视图和车位。

```python
import sys
from dataclasses import replace
sys.path.insert(0, "src")
from autonomy_lab import study
from autonomy_lab.enumeration import Action
from autonomy_lab.fleet import Method, Policy

cfg = study.config_for("slow_cpu")
profile = study.calibration.ServiceProfile(study.read_json(study.PROFILE_PATH))
original = study.make_scenario(cfg, "review-diagnostic", "rank", 2)
at = cfg.sample_us(1, 70)
extra = tuple((at - 300, 300, f"bg{j}") for j in range(4))
loaded = replace(original, background=tuple(sorted(original.background + extra)))

class Once(Policy):
    def decide(self, view, progressive):
        return self.low if view.now_us == at and not view.dark else Action.PRECISE

for scenario in (original, loaded):
    for action in (Action.FAST, Action.PRECISE):
        method = Method("single", False, "silent", Once("fixed", low=action))
        result = study.run_episode(cfg, scenario, method, profile, trace=True)
        row = next(r for r in result.trace["rows"] if r.get("frame") == 70 and r["group"] == 1)
        print(action.value, row["view"], row["bin"], result.cost)
```

原背景下 `J_fast − J_precise` 为 +0.00131028，加入四条隐藏申请后为 −0.00079448。四次在 705000 µs 决定时的许可延迟历史均为 [248, 2401, 248, 248, 641, 2516, 593, 248]，无反馈、CPU 积压为 0，图像档位相同。这是选出的单条外生轨迹上的动作反事实。它推翻“任何队列状态下精路径都更好”的强断言，不能估计条件期望排序的翻转频率或部署收益。报告、上下文与交接须把主格的逐回合结果、任务编码在首条反馈前的默认动作、阈值策略族能表达的动作及未回答的 H1 分清。若不另做条件期望试验，保留 H1 未决即可。模型说明还应指明亮暗标志和用于误差方差的档位直接取自仿真条件，未在图像上另行估计。

**复现入口细节**　Windows 的 GBK 管道输出下，`tables --out <路径>` 写完 UTF-8 表格后仍因打印字符 U+2212 返回错误。设置 `PYTHONIOENCODING=utf-8` 时成功。可修复输出路径模式或在复跑文档注明运行环境。

**修正后交付**　保留原冻结与原留出清单，继承工况、指标、种子和比较口径，登记实现纠正及新旧摘要。检查渐进候选的校准排名和受影响次要臂的配对结果；若冻结选择受影响，报告影响范围及依据。选择只用原校准数据。用可核验的重放或等价证据保留不受影响的结果。事后动作反例标作探索性。原 PR 统一附上修复、回归测试、差异表及可复跑报告后再提交。

## 修正后的独立验收 · 2026-12-07

实现提交 `525f8d41b46b9e448200f22e7153b30dc8e81dfa` 已通过。版本、命令、数值与 CI 见[验收记录](STUDY-001.json)。逐条比对两版留出记录后，五个工况共有 5700 次运行保持相同。慢 CPU 工况的 300 次全部改变。四个主格每次实际选路都用精路径。次要任务编码臂在首条推荐前走过低档动作，纠正后的 r0、r1 分别累计 746 次快路径、746 次渐进路径。验收时已据此校正报告及交接文字。原冻结文件与留出记录仍保留在各自的版本。

独立复跑的 350 次包括全部慢 CPU 回合及其余工况第 0 回合的全部十臂。可在被审实现的根目录按报告第 10 节准备纠正留出记录，设置 `PYTHONPATH=src` 后运行下段；单进程便于交互式执行，验收时为 8 进程。

```python
from pathlib import Path
from autonomy_lab import study

protocol = study.read_json(Path("studies/study_001/protocol.json"))
records = study.read_json(Path("runs/study_001/heldout_corrected/episodes.json"))["records"]
expected = {(r["condition"], r["arm"], r["episode"]): r for r in records}
jobs = []
for condition, arms in protocol["arms"].items():
    episodes = range(protocol["episodes_per_condition"][condition]) if condition == "slow_cpu" else [0]
    for arm, method in arms.items():
        for episode in episodes:
            jobs.append(study.task(study.config_from(protocol, condition), condition,
                                   protocol["heldout"]["namespace"], episode, method, protocol["heldout"]["fidelity"]))
assert len(jobs) == 350
for row in study.run_tasks(jobs, workers=1):
    saved = expected[row["condition"], row["arm"], row["episode"]]
    assert row["status"] == "ok" and all(row.get(k) == saved.get(k) for k in study.OUTCOME_FIELDS)
```
