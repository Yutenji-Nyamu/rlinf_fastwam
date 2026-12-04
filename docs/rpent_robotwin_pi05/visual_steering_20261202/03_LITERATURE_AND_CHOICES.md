# 相关工作与主干选择

核验日期：2026-12-02。本文将原论文/官方源码事实与本项目提议分开。阅读顺序：先看主干表，再看三条可直接落地的方法。

## 1. 选谁做什么

| 位置 | 首选依据 | 本项目采用的部分 | 优先级 |
|---|---|---|---|
| 推理与工具运行 | RPent / Harness VLA | 现有 agent、观测、策略调用、环境反馈链；复用已跑通版本 | P0 |
| 视觉接口、数据标签和闭环 | GR00T 2 附录 G.2 | 抓放点画入当前主相机；已有示教自动重标；保留完整文字训练接收策略 | P0，方法主干 |
| π0.5 接收端训练 | HINT | 已公开双设备FSDP、全参数微调；mask/attention接口留后续 | P0训练参照，P2接口扩展 |
| 粗粒度与细粒度语言监督 | FineVLA | 保持动作不变，构造目标级/步骤级语言；为后续子任务标注提供依据 | P1 |
| 点/框辅助定位监督 | VP-VLA | 关键帧定位损失、分阶段提示；作为基本 SFT 之后的扩展 | P2 |
| 丰富草图、统一推理动作 | Action-Sketcher | 点/框/箭头标注组织；子任务参考图与当前观测分开 | P2 |
| 视觉指令评测维度 | INSIGHT Bench | 按引导类型评价“是否使用指令”；本项目先做目标选择 | P1，评测参照 |
| agent 与策略的接管边界 | Boundary-Aware Policy Learning | 接触片段训练、成功回合再训练 | P3，后续长程分支 |

**本项目采用**：工程继承 RPent＋RoboTwin 2.0＋Sidney 多任务 π0.5；研究设计以 GR00T 2 G.2 为主，HINT 与 FineVLA 补足 π0.5 视觉输入训练和子任务语言标注依据。本轮用视觉标记加完整文字做一次SFT，并接 agent 自动选点。

## 2. GR00T 2：最接近当前问题的完整范式

**原文事实。** G.2 把 agent 的手臂选择、抓取像素点、释放像素点传给策略：抓取为实心圆，释放为十字，按手臂着色，只画当前主相机。标签来自旧示教：检测夹爪抓放事件，将事件时末端位置投影到相机；尚未抓时标下一抓及随后放，已持物时沿用前一抓并标下一放。策略执行全部动作。视觉版 mid-train 20k 步、AdamW、学习率 5e-5；语言版使用相同数据、相机、日程和算力。YAM 配方为 32×GB300。短程 YAM 采用同开局、不同请求的成对指令。[白皮书 G.2，pp.102–104](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102)

**本项目采用。** 标记由统一渲染函数生成，专家原动作保持不变。主接口按原文采用“抓点＋放点＋执行手”；原文配色和时序详见08。仿真状态提供标记时测接收能力，agent 提供标记时测完整系统。两路共用同一接口，只有标记来源不同。

**工程样例。** 在原生A2B任务中，把A放到B左侧。高层给该动作的文字、抓点与左侧放点，π0.5生成动作；训练标签对应原专家实际完成的同一轨迹。任务来源和成对请求接线见[04](04_BASELINE_AND_ENGINEERING_TREE.md)。

## 3. RPent 最新仓库：已经覆盖到采集与 SFT 导出

**官方当前实现。** 本轮IAB核对main为[`d712902bf7f037bb0855f5f36e23fbaecd37b458`](https://github.com/RLinf/RPent/commit/d712902bf7f037bb0855f5f36e23fbaecd37b458)，提交页显示2026-12-01 14:43（+08:00）。 RPent 将 planner、感知与动作能力组织为工具服务；11 月更新增加数据飞轮、RGB-D 工具和外部 MCP 支持。Harness VLA 的原方法把冻结 VLA 作为接触操作工具，agent 结合解析动作与记忆编排执行。[当前仓库](https://github.com/RLinf/RPent) · [Harness VLA 官方说明](https://rpent.readthedocs.io/en/latest/rst_source/resources/harnessvla.html)

RoboTwin 的 `lingbot_act(prompt=...)` 仍只记录提示。`wam_act(prompt=...)` 设置 `override_prompt=True`，随后以本次提示覆盖 `observation["task_language"]` 并调用模型。可以借鉴这一处语义，补入已有 π0.5 适配器。[当前 primitives.py，L221–305](https://github.com/RLinf/RPent/blob/main/robots/robotwin/primitives.py#L221)

`--record-trajectory` 记录推理、工具调用、策略实际指令和动作；`rpent-flywheel` 把成功回合中可归属于 VLA 的已执行连续片段导出为 LeRobot，训练交给 RLinf。官方 RoboTwin 例子使用 LingBot-VLA，10 个训练任务各 5 个测试场景，SFT step500 后 24/50→36/50。[Data Flywheel 官方指南](https://rpent.readthedocs.io/en/latest/rst_source/guides/flywheel.html)

**本项目采用。** 首阶段仍用现有专家示教，增加视觉标签和实际输入记录。以后需要 agent 收集成功/恢复轨迹时，复用 flywheel 的 prediction→executed-action 对齐思路。现有 inference 栈作为第一版底座，新的上游功能按需摘取。

## 4. 与原稿直接相关的三项补充

| 工作与已核版本 | 数据、训练与部署事实 | 本项目的具体用途 |
|---|---|---|
| [HINT v3，2026-11-16，§III-C/Supp.I.1](https://arxiv.org/html/2609.02653v3) · [代码](https://github.com/robot-hint/HINT) | 训练用真值目标/阶段标注生成半透明高亮和 attention prior；部署用在线定位/跟踪产生相同输入。使用 π0.5 与 Wall-OSS；π0.5 从 pi05_base 微调，FSDP、global batch32、50k/80k 步。语义接口自身不新增可训练参数。 | 直接支持“先定义视觉接口，再用一致数据训练接收策略”。高亮与注意力偏置留作点提示之后的两种扩展。 |
| [FineVLA v3，2026-09-02，§3.1–3.2](https://arxiv.org/html/2605.27284v3) | 同源轨迹配粗目标级或细过程级指令；共有轨迹的图像和动作相同。FG:Raw 是两类数据的采样权重。分别研究 OFT 的 L1 动作头及 GR00T 风格 flow action head；训练含粗细语言混合。 | 当前保留任务级文本；后续按实际动作阶段补充一致的子任务文本，与视觉标记共同输入同一策略。 |
| [Action-Sketcher v1，2026-01-04，附录 A.2–A.3/C.1](https://arxiv.org/html/2601.01618v1) | 夹爪事件切段，SAM 找掩码/位移，GPT-4o 产子任务和 JSON 草图；主实验用人工修订集。动作阶段输入当前观测、参考草图及状态，接原专家动作。第三阶段冻结视觉编码器，更新 LLM 与 flow action expert。 | 复用“结构化草图＋固定绘图器”及数据字段；多阶段推理训练和自适应模式切换放在基本视觉服从之后。 |

以上为来源与用途映射；已采用的配置、实现及验收状态统一见[04 实现树](04_BASELINE_AND_ENGINEERING_TREE.md)。

## 5. VP-VLA 与 INSIGHT：补训练信号与评测

**VP-VLA v3（2026-05-09）。** VLM 判断子任务和目标，SAM3 定位，生成物体十字或放置框。主方案将视觉接口图与原观察一起输入；直接覆盖主 RGB 是其消融。训练动作 L1，同时在关键帧让 VLM 预测离散坐标，用 CE 只更新 VLM 对应参数；辅助权重 0.1。原配方基于 QwenOFT，而本项目保留 π0.5 原动作损失。[论文 §3/§4.1/§4.5](https://arxiv.org/html/2603.22003v3) · [数据与训练代码](https://github.com/JIA-Lab-research/VP-VLA)

**本项目提议。** 基础“标记图＋动作监督”跑出接收能力后，再判断是否增加关键帧点位置预测。独立提示图、mask、高亮、attention prior 各自是可选择的接口，不在首版同时叠加。

**INSIGHT Bench（CVPR 2026）。** 研究物体现场文字与符号的使用，例如动作方向和程序性指令，并将视觉引导与物理约束绑定。它提供引导类别、仿真框架与轨迹数据。[CVPR 正式论文页](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_INSIGHT_Bench_Towards_Grounded_IN-SItu_Guidance_for_Robotic_ManipulaTion_CVPR_2026_paper.html)

**本项目提议。** 首阶段报告目标选择正确率和整局成功率，并做同开局换标记的成对任务。以后扩到箭头、动作类型、禁碰物体时，再使用 INSIGHT 的分类组织任务；这个成对实验的直接先例是 GR00T 2 的短程 YAM 协议。

## 6. 后续分支的位置

[Boundary-Aware Policy Learning（2026-11-24）](https://arxiv.org/abs/2611.32238) 训练具有明确接管范围的接触策略，再用成功系统轨迹把接管时机向前扩展；适合之后研究“何时交给低层”与恢复。当前主干研究的是“低层怎样读懂高层给的空间指令”。

[Code as Policies](https://code-as-policies.github.io/) 与 [VoxPoser](https://voxposer.github.io/) 可作为语言程序和空间中间表达的经典来源。首版用一条固定的 `mark_target(...)` 工具调用表达坐标，工具负责画图；模型不需要每回合重新生成绘图库实现。

## 7. 决策顺序

1. 固定旧 RPent＋π0.5 推理栈和视觉工具协议。
2. 同一专家轨迹同时补细语言与视觉点，形成一份增强数据；保留同开局换目标的接口诊断。
3. 记录原模型的指令遵循，再做一次视觉＋语言联合SFT，按同一推理链比较训练前后。
4. 先用正确点测低层，再用 agent 点测系统；两路都记录 VLA 实收图、实际指令和动作。
5. 根据错误类型选择下一项：语言细化、定位损失、连续跟踪、丰富草图、接管恢复。每轮只增加解决当前问题的一项。
