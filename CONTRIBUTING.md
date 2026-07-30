# 开发与审查

运行 `python -B tools/resume.py` 查看当前任务、工作树、版本、角色与接续段。只打开当前阶段需要的资料。按[决策 0008](docs/decisions/0008-independent-review.md)执行，历史记录保留原分工。一个问题对应一项完整交付，沿用一个分支和 PR。操作见 [Git 约定](docs/GIT.md)。

## 状态与责任

每次转移在 [state.json](project/state.json) 的 `prior_states` 追加旧状态，更新 `status` 和 `current_task`。任务书写明问题、信息权限、资源、可改范围、验收反例和不同结果的继续条件。在「接续」段只保留当前有效的提交、证据入口、下一动作与阻塞。

| 阶段 | 动作 |
| --- | --- |
| ready → in_progress | Codex 核对基线和契约，登记实际参与实现的上下文 UUID 到 `implementation_contexts`，后续接手追加。 |
| in_progress | 自主完成实现、测试、校准、冻结、正式运行与报告。行为与回归测试一起提交。语义变化先记决定和恢复条件。 |
| in_progress → in_review | 提交完整可复跑交付，记录基线、命令、环境、证据与局限。固定待审 HEAD。 |
| in_review → changes_requested → in_progress | 审查者一次列出影响验收的发现、输入、差异和复验办法，开发者批量修复后重新送审。 |
| in_review → accepted | 独立审查者自己提交验收记录和状态。已明确的下一问题可同时登记为 ready。 |
| accepted → in_review | 需要改判时清空通过引用，保留 Git 历史。 |
| 活动任务 → deferred → ready | 在任务书记下阻塞依据与恢复条件，切换当前任务。 |

相同契约内的失败、负结果和宽区间直接按预案处理。若合理选择会改变可见信息、时序、成本、基线公平性或证据用途，Codex 用最小反例记录选择及影响，暂停依赖部分，其他工作继续。改变用户目标、资源承诺或超出授权才请用户决定。不得根据留出结果重定主比较。

## 独立审查

完整交付前运行 `python -B tools/verify.py` 和任务专属验证，新增模块登记[允许依赖](project/dependencies.json)。双平台结果引用相同提交的 CI。保留随机流、输入与重放命令，分开说明解析、虚拟时间和墙钟证据。

在授权范围内由全新、未参与实现的 Codex 上下文直接读取仓库，输入仅需任务编号、基线、待审完整提交和证据路径。核对工作树和完整差异，优先构造可能推翻结论的反例，独立复跑关键验证。已有退回记录时按累计增量复核受影响部分。禁止同一实现上下文切换称谓后自审。暂不可用时保留 `in_review`，由下一独立上下文直接接续。

通过时由审查者在 `docs/reviews/<编号>.json` 写入 `task`、`reviewer`（Codex）、`review_context`（审查上下文 UUID）、`verdict`（accepted）、`revision`（被审实现完整提交）、`counterexample`（尝试及结果）、`checks`（非空列表，每项含实际 `command` 和 `outcome`）。在状态表登记 `review_record`。审查后的行为、输入或结论变化须重验。旧版已验收记录按原格式保留。

## 发行检查

已有 Python、pip 22.3+、setuptools 61+ 和 wheel 的环境中，可运行以下独立检查。它会将发行输入复制到临时目录、离线构建 wheel、安装到干净的临时虚拟环境，再调用安装后的命令与源码入口逐项对照。常规开发和验证无需这些构建依赖。

```sh
python -B tools/check_distribution.py
```

在 Windows 上，若构建器的深层临时路径超过环境上限，可在当前 PowerShell 会话将 `$env:TMPDIR` 指向较短的可写目录后运行这条命令。
