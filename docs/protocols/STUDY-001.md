# STUDY-001 冻结协议

本文件由 `tools/run_study.py freeze` 从 [`studies/study_001/protocol.json`](../../studies/study_001/protocol.json) 生成，二者内容一致。冻结时间 2026-12-07T00:44:52Z。提交本文件和配置后才运行留出回合，留出清单记录冻结提交。

## 问题与主比较

多组引导车与跟随车共享一条半双工信道。比较在相同外生场景下，允许付费的队列反馈与否、允许同帧渐进精化与否，对闭环代价 J 的影响。主比较的反馈设计为两比特的已登记剩余空口时间量化码；对照为等长、同机会的无信息帧，以及同字母表、同机会、同调参预算的任务代价编码。免费全队列臂只作参考，是唯一读取队列的臂。

| 对照 | 定义（回合级配对差，正值有利于后者） |
| --- | --- |
| V（互斥） | J(r0 静默) − J(r0 量化反馈) |
| V（渐进） | J(r1 静默) − J(r1 量化反馈) |
| 交互差 I | V（互斥） − V（渐进） |
| 广播代价 | J(无信息帧) − J(静默) |
| 内容收益 | J(无信息帧) − J(量化反馈) |
| 任务编码对量化 | J(任务编码) − J(量化反馈) |
| 免费队列价值 | J(静默) − J(免费全队列) |

## 主指标与判读

每拍代价为 (e_p/10 mm)² + (e_v/20 mm/s)² + (u/500 mm/s²)²，对各组和预热 50 拍之后的控制拍取平均。最小有意义差异 δ_J = 0.05：About 0.7 mm of RMS gap error or 0.6 mm/s of RMS speed error at the pilot's operating point, against tolerances of 10 mm and 20 mm/s; an engineering reference, not a validated requirement.

区间：two-sided 95% Student t interval of episode-level paired differences。各工况的独立留出回合数见工况表，依据：per condition, the smallest n whose t interval half-width is at most delta_J/2 at the pilot's largest standard deviation among V_exclusive, V_progressive and the interaction; at least 30, at most 1000 by the local budget。判读：区间下界高于 δ_J 为有意义收益，上界低于 −δ_J 为有意义损失，整段落在 ±δ_J 内为等效，其余按方向记为不足 δ_J 或未定。

失败口径：组失败指|e_p| > 3 tol_p at any tick after warm-up, counted and kept in J；回合失败指an exception or a non-finite J in a run: the run is stored as failed with its error, its episode leaves every paired contrast of that condition, the planned, complete and failed counts are reported, and every verdict of that condition reads incomplete；超时：none: every episode runs its fixed horizon。

完整性：analysis stops without output when the episodes name another protocol or code digest, when a planned (condition, arm, episode) run is missing, repeated or joined by an unplanned one, or when a run's namespace, run id, method or configuration differs from this plan。

## 工况

| 工况 | 背景业务 | 负载 | 计算耗时倍数 | 留出回合 |
| --- | --- | ---: | ---: | ---: |
| light | poisson | 0.1 | 1 | 30（第 0 至 29 回合） |
| periodic | periodic | 0.35 | 1 | 30（第 0 至 29 回合） |
| poisson | poisson | 0.35 | 1 | 30（第 0 至 29 回合） |
| bursty | bursty | 0.35 | 1 | 450（第 0 至 449 回合） |
| saturated | poisson | 0.65 | 1 | 30（第 0 至 29 回合） |
| slow_cpu | poisson | 0.35 | 8 | 30（第 0 至 29 回合） |

共同设定：3 组，控制周期 10000 µs，每回合 400 拍；信道 1 bit/µs，每帧固定开销 40 µs，头部 10 字节；引导车速度 500 mm/s，跟随间距 1500 mm，加速度扰动 400 mm/s²（逐拍相关系数 0.95）。慢 CPU 工况按倍数放大实测服务时间，属灵敏度检验，不是本机测量。

## 各臂冻结的设定

| 工况 | 臂 | 冻结的规则 |
| --- | --- | --- |
| bursty | r0_filler | always precise; dark images always precise |
| bursty | r0_oracle | always precise; dark images always precise |
| bursty | r0_quantized | code thresholds [250, 1000, 4000] us, broadcast; always precise; dark images always precise |
| bursty | r0_silent | always precise; dark images always precise |
| bursty | r0_task | follow the recommendation; always precise; dark images always precise |
| bursty | r1_filler | always precise; dark images always precise |
| bursty | r1_oracle | always precise; dark images always precise |
| bursty | r1_quantized | code thresholds [250, 1000, 4000] us, broadcast; always precise; dark images always precise |
| bursty | r1_silent | always precise; dark images always precise |
| bursty | r1_task | follow the recommendation; always precise; dark images always precise |
| light | r0_filler | always precise; dark images always precise |
| light | r0_oracle | always precise; dark images always precise |
| light | r0_quantized | code thresholds [250, 1000, 4000] us, broadcast; always precise; dark images always precise |
| light | r0_silent | always precise; dark images always precise |
| light | r0_task | follow the recommendation; always precise; dark images always precise |
| light | r1_filler | always precise; dark images always precise |
| light | r1_oracle | always precise; dark images always precise |
| light | r1_quantized | code thresholds [250, 1000, 4000] us, broadcast; always precise; dark images always precise |
| light | r1_silent | always precise; dark images always precise |
| light | r1_task | follow the recommendation; always precise; dark images always precise |
| periodic | r0_filler | always precise; dark images always precise |
| periodic | r0_oracle | always precise; dark images always precise |
| periodic | r0_quantized | code thresholds [250, 1000, 4000] us, broadcast; always precise; dark images always precise |
| periodic | r0_silent | always precise; dark images always precise |
| periodic | r0_task | follow the recommendation; always precise; dark images always precise |
| periodic | r1_filler | always precise; dark images always precise |
| periodic | r1_oracle | always precise; dark images always precise |
| periodic | r1_quantized | code thresholds [250, 1000, 4000] us, broadcast; always precise; dark images always precise |
| periodic | r1_silent | always precise; dark images always precise |
| periodic | r1_task | follow the recommendation; always precise; dark images always precise |
| poisson | r0_filler | always precise; dark images always precise |
| poisson | r0_oracle | always precise; dark images always precise |
| poisson | r0_quantized | code thresholds [250, 1000, 4000] us, broadcast; always precise; dark images always precise |
| poisson | r0_silent | always precise; dark images always precise |
| poisson | r0_task | follow the recommendation; always precise; dark images always precise |
| poisson | r1_filler | always precise; dark images always precise |
| poisson | r1_oracle | always precise; dark images always precise |
| poisson | r1_quantized | code thresholds [250, 1000, 4000] us, broadcast; always precise; dark images always precise |
| poisson | r1_silent | always precise; dark images always precise |
| poisson | r1_task | follow the recommendation; always precise; dark images always precise |
| saturated | r0_filler | always precise; dark images always precise |
| saturated | r0_oracle | always precise; dark images always precise |
| saturated | r0_quantized | code thresholds [250, 1000, 4000] us, broadcast; always precise; dark images always precise |
| saturated | r0_silent | always precise; dark images always precise |
| saturated | r0_task | follow the recommendation; always precise; dark images always precise |
| saturated | r1_filler | always precise; dark images always precise |
| saturated | r1_oracle | always precise; dark images always precise |
| saturated | r1_quantized | code thresholds [250, 1000, 4000] us, broadcast; always precise; dark images always precise |
| saturated | r1_silent | always precise; dark images always precise |
| saturated | r1_task | follow the recommendation; always precise; dark images always precise |
| slow_cpu | r0_filler | always precise; dark images always precise |
| slow_cpu | r0_oracle | always precise; dark images always precise |
| slow_cpu | r0_quantized | code thresholds [250, 1000, 4000] us, broadcast; always precise; dark images always precise |
| slow_cpu | r0_silent | always precise; dark images always precise |
| slow_cpu | r0_task | follow the recommendation; always precise; dark images always precise |
| slow_cpu | r1_filler | always precise; dark images always precise |
| slow_cpu | r1_oracle | always precise; dark images always precise |
| slow_cpu | r1_quantized | code thresholds [250, 1000, 4000] us, broadcast; always precise; dark images always precise |
| slow_cpu | r1_silent | always precise; dark images always precise |
| slow_cpu | r1_task | follow the recommendation; always precise; dark images always precise |

可关闭反馈时各工况的设计期选择（依校准验证回合）：

| 工况 | 互斥 | 渐进 |
| --- | --- | --- |
| bursty | r0_silent | r1_silent |
| light | r0_silent | r1_silent |
| periodic | r0_silent | r1_silent |
| poisson | r0_silent | r1_silent |
| saturated | r0_silent | r1_silent |
| slow_cpu | r0_silent | r1_silent |

## 种子、输入与资源

命名空间：调参用 calibration episodes 0-7，验证用 calibration episodes 1000+，留出用 heldout episodes 0..n-1。种子派生：SHA-256 of 'namespace/condition/episode/stream/...'; first 8 bytes as the seed。

输入指纹：服务轮廓版本 `1a3390eace8b548a`，SHA-256 `c7c7112756413b8f8b8274fa24317cc4dabd1b7adfd03431084aba673abd70b7`；调参记录 `8e80da7d38ddc271bf1555935f4cef0985c8656333833a0bbbdbcd67ad93c3ce`；验证记录 `da46f07c15da5c5b899d20f7a90c120b5540484535cdcbafaaa5d293db6e0adc`；包源码摘要 `1790801a11eed8a535b5d9fa5a1a50af20c1047026dc72a02be412ff11ee887d`（冻结时的代码提交 `6233f9c658ab7f22927ba5a55aa8e26187ada489`）。留出回合用命名空间 `heldout`，回合编号见工况表，replay 保真度。

本机资源：8 个工作进程，内存上限 4096 MB；验证阶段每臂每回合约 1.22 s，单进程峰值约 59 MB。留出共 6000 次运行，预计墙钟约 15 分钟。批量运行采用 replay 保真度，验证用 image fidelity on the first episodes of each condition。
