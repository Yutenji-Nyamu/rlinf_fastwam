# 视觉指挥：原文与源码配方对照

当前实现以[04](04_BASELINE_AND_ENGINEERING_TREE.md)为准：GR00T2圆点/十字、不加线，一份细语言＋视觉增强数据、一次SFT。其他模型batch与完整参数口径集中在[09](09_TRAINING_AND_MULTITASK.md)。下文同时保留已阅读的后续表达与历史实现依据。

核验日期：2026-12-02。本页记录 GR00T 2 G.2、HINT v3 与本项目既用 π0.5 基座的实际做法；数值按来源分列，项目实施与验收见第10节。空白单元格表示该处原文/源码未给出。

## 1. GR00T 2：抓放点接口与训练

主来源：[官方白皮书，附录 G.2，印刷页 102–107](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102)。以下页码为 PDF 页脚页码。

| 项目 | 原文实际做法 | 定位 |
|---|---|---|
| agent 输出 | 当前动作手臂、抓点、放点、子步骤语言 | p.102 Visual Guidance Interface；p.103 Agent Loop |
| 点的坐标 | 一个场景相机图像中的像素坐标 | p.102 |
| 图案 | 抓点：实心圆；放点：加号十字 | p.102 |
| 配色 | 左臂 magenta；右臂 cyan | p.102 |
| 绘制范围 | 仅当前动作臂；仅场景相机当前帧 | p.102 |
| 半径/线宽/RGB 数值 |  | p.102 未列 |
| 归一化坐标范围 |  | p.102 仅称 pixel coordinates |
| 输入语言 | 含动作臂的子步骤指令，取代整任务指令 | pp.102–103 |
| agent 重新推理 | 释放事件、完成检查器判断完成、或 45 秒无步骤结束 | p.103 Agent Loop |
| 步内点的重新定位/跟踪频率 |  | p.103 未列 |
| 标签来源 | 现有示教逐臂识别抓/放事件；取事件时末端位置投影 | p.103 Mid-Training |
| 尚未抓取时 | 下一次抓点＋其后的放点 | p.103 |
| 已持物时 | 前一次抓点＋下一次放点 | p.103 |
| 标哪只手臂 | 下一个实际动作臂；不会只标另一个当前不动作臂 | p.103 |
| 训练语言 | 有子任务标注则用子任务，否则整任务 | p.103 |
| 初始化/优化 | pretrained GR00T 2；AdamW；20k steps；LR 5e-5；warmup-stable-decay | p.103 |
| 冻结模块、β、weight decay、warmup 步数 |  | G.2 未列具体值 |

具身差异来自 [p.104，Table 21](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=104)：

| 项目 | YAM | Dexter |
|---|---|---|
| 标记相机 | top | head |
| 全部输入相机 | top、双 wrist、bottom | head、双 wrist |
| 事件检测依据 | gripper opening | fingertip contact forces |
| 投影标定 | 实验室数据逐工位标定；额外遥操 nominal camera model | nominal camera model |
| 数据 | 额外遥操约 14k 小时，权重 .7；实验室约 340 小时，权重 .3 | YAM 混合数据，权重 .71；Dexter 约 11.3k episodes，权重 .29 |
| global batch / GPU | 320 / 32 × GB300 | 448 / 64 × GB300；平均 320 YAM＋128 Dexter |
| action chunk | 预测 48；每次执行前 30；动作 30 Hz | 同左 |

## 2. GR00T 2：训练与测试对照分别是什么

| 层次 | 原文协议 | 定位 |
|---|---|---|
| 两个训练分支 | 同数据、相机、优化日程与计算；一个加 markers，一个无 markers | p.103 Mid-Training |
| 真实机器人三组 | language-only checkpoint＋整任务；同 checkpoint＋agent 子指令；point-conditioned checkpoint＋agent 子指令与标记 | p.104 Evaluation Settings |
| agent 一致性 | 两组用同 agent loop；纯语言组的 prompt 去掉 points | p.104 |
| 短程配对总计（含 what/where 与 how） | 同初始场景、不同所需行为；YAM 24 对/48 指令，各 3 trials | p.104 Short-Horizon Instruction Following |
| 同一个视觉模型去标记 | LIBERO 仿真含 point checkpoint 有标记/无标记对照 | p.107 Simulation Test |
| 仿真使用的标记形态 | 较早接口：时间着色的末端路径＋下一抓/放事件的圆点 | p.107 |

这对应的来源主干是“同示教语言与动作监督，增加视觉输入后训练，再检查指令遵循”。严格逐条固定 agent 输出文字、只开关标记，可作为本项目的控制变量实现；它与 p.104 的“相同 agent loop”分别记录。

## 3. HINT：输入与标签的精确做法

主来源：[HINT v3 正文与补充材料](https://arxiv.org/html/2609.02653v3)。

| 项目 | 实际做法 | 定位 |
|---|---|---|
| 策略输入 | 三视角图像、本体状态、当前子指令；视觉语义作用于被路由的视角 | §III-C，Eq.5–6 |
| 子指令是否保留身份 | 保留；正文示例为 pick up the apple；动作输入仍含 ℓ_k | §III-B，Eq.2；§III-C，Eq.6 |
| 初始定位 | bbox；Qwen 输出坐标归一化 0–1000 | Supp.III.1 grounding prompt |
| mask 生成 | SAM2.1 Hiera-S，由框初始化，逐路由相机维护状态 | Supp.III.3 |
| 刷新 | pattern 切换更新语义；其间跟踪同一目标；tracking confidence < .5 时重新 grounding | Supp.III.3 |
| memory window | 24 帧 | Table S3 |
| 训练标签 | ground-truth pattern 与 target annotations 离线生成策略输入 | Supp.I.1 |
| 动作数据 | 遥操 30 Hz；sort/spell/peg 分别 50/80/150 demonstrations | §IV-A Data Collection |
| mask 外观 | RGB (0,220,120)，opacity .32，白色边界 3 px | Supp.I.1 |
| π0.5 输入与 patch | 224×224；16×16 patch grid | Table S1 |
| attention prior | mask 每 patch 覆盖比例，在选定层加到视觉 self-attention 与 action→vision 的 softmax 前 logits | §III-C，Eq.7–13 |
| 基线对照 | 同 demonstrations、optimization、action-backbone initialization；改变策略所见语义接口 | Supp.I.1 |
| 额外可训练接口参数 | 无；下表源码设置 alpha 为 fixed | §III-C；Supp.I.1 |

这里对应“子指令＋目标 mask”。原文的正式语义协议保留语言，未将“固定中性语言、只交换 mask”列为主对照。

## 4. HINT：π0.5 的训练配方与更新范围

论文参数来自 [Supp.I.1，Table S1](https://arxiv.org/html/2609.02653v3)；源码入口为 [`training/config.py`](https://github.com/robot-hint/HINT/blob/main/policy/pi/src/openpi/training/config.py)。代码行号按 GitHub 一基计数。

| 参数 | HINT π0.5 实际值 | 原始定位 |
|---|---|---|
| 初始化 | pi05_base | Table S1；config.py L421、463、547 |
| sort / spell / peg steps | 50k / 80k / 80k | Table S1；config.py L548、464、422 |
| global batch | 32 | Table S1；config.py L549、465、423 |
| 学习率 | peak 2e-5 → 2e-7 | Table S1；config.py L539–544 等 |
| warmup / cosine decay_steps | 5k / 50k | 同上 |
| AdamW gradient clip | 1.0 | Table S1；config.py L545 等 |
| EMA | .999 | Table S1；config.py L546 等 |
| β / ε / weight decay | (.9,.95) / 1e-8 / 1e-10 | 论文 π0.5 列空；[`optimizer.py` L64–69](https://github.com/robot-hint/HINT/blob/main/policy/pi/src/openpi/training/optimizer.py#L64) 的默认值，task config 只覆写 clip |
| fsdp_devices | 2 | [`config.py` L426](https://github.com/robot-hint/HINT/blob/main/policy/pi/src/openpi/training/config.py#L426)、468、552 |
| workers / save interval | 32 / 5k steps | config.py L424–425 等 |
| 模型计算 dtype | bfloat16 | [`pi0_config.py` L20](https://github.com/robot-hint/HINT/blob/main/policy/pi/src/openpi/models/pi0_config.py#L20)；Table S1 的 π0.5 precision 列为空 |
| action horizon | 50 | pi0_config.py L25 |
| 动作处理 | extra_delta_transform=True | config.py L406、448、532 |
| 冻结设置 | freeze_filter=nnx.Nothing；三份 task configs 未覆写 | [`config.py` L328](https://github.com/robot-hint/HINT/blob/main/policy/pi/src/openpi/training/config.py#L328) 与 L388–553 |
| 参数实际更新 | 全部 nnx.Param 进入梯度与优化器 | config.py L378–380；[`train.py` L140–148](https://github.com/robot-hint/HINT/blob/main/policy/pi/scripts/train.py#L140) |
| ViT injection 层 | 6,12,14,15,16,17,18,20,24；alpha=1，fixed | config.py L393–396 等；层号是一基 |
| Gemma action→vision 层 | 15,16,17,18；alpha=1，fixed | config.py L397–400 等；层号是一基 |

按当前发布源码推得：视觉编码器、语言骨干和 action expert 都参与适配；无需另训练接口 gate。论文 Supp.I.2 的“stem/layers 1–2 冻结、layers 3–4 微调”属于独立 Pattern Router，并非 π0.5。

## 5. 我们现用基座的整套配方

来源：[SidneyXie/pi05_robotwin 模型卡，Training configuration](https://huggingface.co/SidneyXie/pi05_robotwin#training-configuration)。

| 项目 | 模型卡值 |
|---|---|
| 栈/初始化 | LeRobot/PyTorch；lerobot/pi05_base |
| 数据 | robotwin_unified，27,500 episodes，30 FPS |
| 训练 | 50k steps；batch 16；AdamW；LR 2.5e-5 |
| 调度 | warmup 1k；cosine decay 30k；最终 LR 2.5e-6 |
| weight decay | .01 |
| 模块 | vision encoder frozen: No；expert-only training: No |
| 显存相关配置 | gradient checkpointing enabled |
| 图像增强 | disabled |
| 动作 | absolute joint-space，14 DoF，chunk 50 |

当前配方沿用现有 RoboTwin 权重、动作/归一化接口及基座完整优化参数，以视觉标记加完整文字做一次50k SFT；视觉、语言与动作模块联合适配有基座和 HINT 两处参照。HINT 的 batch、LR、weight decay 作为另一套来源分列。

## 6. 当前发布状态与工程对应

| 组件 | 2026-12-02 核验结果 | 链接 |
|---|---|---|
| GR00T 2 G.2 | 方法原文可读；项目页仍显示 Code Available in December | [官方项目页](https://research.nvidia.com/labs/gear/gr00t-2/) |
| HINT | 训练、渲染、推理与 π0.5 配置源码可读 | [GitHub](https://github.com/robot-hint/HINT)；[π policy 文档](https://github.com/robot-hint/HINT/blob/main/docs/pi_policy.md) |
| GR00T 2 接口对应 | 双抓放点＋动作臂配色 | G.2 pp.102–104 |
| HINT 接口对应 | 被路由视角中的目标 mask；可再加 attention bias | §III-C；Supp.I.1 |
| 单红十字 | 当前未采用；主接口已选G.2抓圆、放十字和动作臂配色 | G.2 pp.102–104 |

当前100局标记数据与一次50k SFT配置已对齐；两步验收和正式排队状态见第10节。


## 7. 任务选择与对照的细项依据

核对：2026-12-02。供主规划整合；仅讨论，没有采数或改环境。

### 1. 选择：原生 Place A2B 左/右任务族

首个任务族建议直接选 RoboTwin 的 `place_a2b_left` 与 `place_a2b_right`：把物体 A 放到参照物 B 的左边或右边。保留现有物体、专家、动作接口和成功函数。该选择取代此前“一瓶两垫”的新场景提案。

选择依据是三处已经存在的东西：Action-Sketcher 用过这个任务族；RoboTwin 有原生实现；1 机已有对应示教。它直接对应“放在哪里”的视觉指导。

### 2. 文献事实 → 本项目采用什么

| 来源 | 原文事实 | 本项目采用 |
|---|---|---|
| GR00T 2，G.2，p104–105、Fig.56 | YAM 短程测试使用共享初始场景的反事实指令对：场内有干扰物，两条指令只改变所要求行为。主系统比较原任务语言、agent 逐步语言、agent 逐步语言＋视觉标记。 | 用共享初景和相反目标检查指令是否改变行为；主视觉组保留完整逐步语言，再加标记。 |
| Action-Sketcher，主表与 Appendix C | 五个 RoboTwin 评估项是 Stack Blocks、Hang Mugs、Empty Cups、Place A2B Left、Place A2B Right。作者为其复杂版增加杂物、提高相机、延长回合。 | 复用其中的 A2B 任务语义和现有原生实现；首先保留我们的已跑通场景配置。 |
| HINT，IV-A、Supp.I.1 | 基线与 HINT 共用示教、优化方案、动作骨干初始化；训练时由真值阶段/目标离线生成接口，部署由在线定位跟踪生成同式接口；其动作策略经过微调。 | 用专家轨迹补视觉条件，保留完整文字，保持训练—部署标记一致。 |
| VP-VLA，§3.3、§4.4 | 既有演示经子任务识别与分割，补逐帧目标标注；蛋盒实验以行列文字给基线，以目标区域框辅助视觉组。 | 文字明确完整目标；视觉标记和动作标签来自同一有效目标。 |

原始来源：[GR00T 2 官方白皮书 G.2](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=104) · [Action-Sketcher 原论文](https://arxiv.org/html/2601.01618v1) · [HINT 原论文与附录](https://arxiv.org/html/2609.02653v1) · [VP-VLA 原论文](https://arxiv.org/html/2603.22003v3)。

### 3. 当前源码和数据已经提供什么

1 机 2026-12-02 22:04 已核对两份任务源码与数据 metadata；本批统计见[轻量数据回执](../../../exports/visual-steering-1202/public/data-summary.json)。

| 项目 | 现场事实 |
|---|---|
| 原生专家 | 两任务都先抓 A、抬起，再放到 B 的 `x ± 0.13`；正负号对应目标侧 |
| 成功判定 | A/B 平面距离、y 对齐及双夹爪打开的条件一致；分别要求 A.x 小于或大于 B.x |
| 左侧示教 | `/data/chenyiteng/datasets/robotwin2/canonical/place-a2b-left-aloha-clean50-20261023`，metadata 记 50 episodes |
| 右侧示教 | `/data/chenyiteng/datasets/robotwin2/canonical/place-a2b-right-aloha-clean50-20261023`，metadata 记 50 episodes |
| 数据字段 | 三路 640×480 RGB、14 维 state/action；LeRobot v2.1 |

这里的 50 是已存在资产数量，不是本轮提出的数据预算。

官方当前源码也采用相同任务语义：[left](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/place_a2b_left.py)、[right](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/place_a2b_right.py)。本项目实施版本以已验收现场为准。

### 4. 两个层次的工程工作

**先复用原任务做视觉标记＋完整文字SFT。** 两份既有数据组成一个含左右放置的任务族；同一条轨迹保留原图和标记版本，动作答案一致。语言保留“把 A 放到 B 的左边／右边”的完整要求。正式训练读取marked，raw用于查看原图与标签对应。

**共享初景成对测试属于目标条件的最小接线。** 现场两份 `load_actors()` 的参照物采样依目标侧而变：当 A.x>0，左任务 B.x 使用 `[0.18,0.23]`，右任务使用 `[-0.1,0.1]`；循环退出条件的方向也不同。因此同 seed 跑两个原 task，会走不同布局采样。

要采用 GR00T 2 的共享初景协议，建议复用同一份场景记录/恢复入口，并把目标侧独立传给已有专家落点和已有成功判定：

```text
同一 A/B 资产、初始位姿、相机和机器人状态
  ├─ goal_side=left  → 原左侧专家落点/成功判定
  └─ goal_side=right → 原右侧专家落点/成功判定
```

这是现有 A2B 任务的条件化适配，场景中仍只有原来的 A 和 B。实现时将“采场景”和“选目标侧”分开；本轮没有创建统一任务，也没有更换专家规划器、筛选种子或确定测试规模。

### 5. 对此前对照建议的收敛

GR00T 2 / HINT 的语言与视觉对照保留为论文依据。本轮先完成 **完整文字＋标记图** 的单次SFT与训练后执行，原图版本保留作数据参照。

此前提出的“文字固定为目标中性描述，只换标记”是我们额外设计的视觉依赖诊断；若之后采用，单列为本项目补充测试。它与 GR00T 2 的“同场景换指令”有关，但不是论文逐字规定的 caption 协议。

实施前仍需落定的技术项集中在 [RESEARCH_CAVEATS.md](RESEARCH_CAVEATS.md)；本文件只固定任务来源、现有资产和最小适配边界。


## 8. Agentic-Teacher 恢复数据的细项依据

核对：2026-12-02。唯一论文主干为 [Agentic-Teacher v1](https://arxiv.org/html/2611.17394v1)，重点读 §3.1–3.3、§4.1、Appendix A–D。下表的“论文事实”“本地选择”“必要适配”分别列出。

### 1. 原文对应表

| 问题 | 论文事实摘要 | 精确出处 |
|---|---|---|
| 失败从哪来 | 每任务运行基座 50 次；用指令、图像、动作与可用成功参考诊断 | §3.1、§4.1 |
| 从哪帧接管 | 选择前置条件仍成立的阶段入口，或配置的失败窗口；按失败机制聚类 | Appendix A |
| 怎么还原 | 重建环境，重放 VLA 动作前缀；比对状态和观测 | Appendix A |
| agent 用什么 | 技能／程序／工具文档；SAM3、Contact-GraspNet、PyRoki | §2、§3.2 |
| 怎样迭代代码 | 完整程序先测 1 个起点，再测 2 个，再扩到余下；反馈包含结果、录像、动作 | §3.2、Appendix B |
| 什么纳入数据 | 程序无错误、完成剩余任务、环境判成功；接回 VLA 前缀，并混合基座成功局 | Appendix B、§3.3、§4.1 |
| 怎样记录动作 | 记录名义动作、扰动、实际执行动作和噪声种子；夹爪不加噪 | Appendix C |
| 怎样更新 | 加噪扩展、删空闲帧、冻结基座 FM loss 筛选后，做 FM 监督训练；独立评估更新后的 VLA | §3.3、Appendix C–D |

具体实例见 **Figure 2**：碗的抓取偏位，介入点为第 30 步；任务级结果与失败模式见 **Table 1、Table 3**。

所有出处均指[同一版本原文](https://arxiv.org/html/2611.17394v1)，据章节号定位。

### 2. 原配方中的数值入口

| 项目 | 已定位的原文配置 |
|---|---|
| OSC 动作扰动 | Appendix C：ρ=0.85；平移 σ=0.03、旋转 σ=0.02；截断于 3σ，坐标已归一化 |
| 空闲判据 | Appendix C Eq.4：平移 1 mm、旋转 3 mrad、手指 0.1 mm；保留夹爪指令变化和首尾帧 |
| 冻结模型评分 | Appendix C：4 个 H50 完整块，每块 32 次采样；评分 seed=7 |
| LIBERO 训练例 | Table 2：lr=5e-5，global batch=32，H20，10k steps；warmup=200，cosine=10k，最低 lr=1e-6；4 GPU DDP，seed=42 |

这些数值用于准确找到原配方。RoboTwin π0.5 的动作与归一化入口由本地既有实现决定。

### 3. 我们选择怎样落地

**选择：把这篇的数据引擎接到已跑通的 RPent＋RoboTwin＋Sidney π0.5 上。代码老师产生恢复示教，训练时再让视觉提示与这些正确动作配对。**

| 环节 | 本地选择 | 已有实现依据／必要适配 |
|---|---|---|
| 基座 rollout | 用当前多任务 Sidney π0.5；先固定原权重、原动作契约 | [策略适配器](https://github.com/Yutenji-Nyamu/rpent_robotwin_lingbotvla/blob/3d2d6798855e7be1c7d88d49730a98653c26ab76/robots/robotwin/pi05.py#L50)；三相机、QPOS14、H50 |
| 诊断材料 | 在既有运行记录上增加逐动作图像、实际动作和当前有效提示 | [RPent 观测记录](https://github.com/RLinf/RPent/blob/161be6bfe7574c4b9770abd5b53617136127bb98/robots/robotwin/tools.py#L316)已有图像、关节状态、任务文字、结果；逐动作采数接原生动作出口 |
| 介入点与分组 | 用实际失败轨迹确定阶段与机制；保留 episode、frame 和诊断依据 | 采用 Appendix A 的组织方式；不预置人为三类失败或固定 30 个状态 |
| 恢复起点重建 | 固定 seed reset，再按记录重放到所选帧 | [reset](https://github.com/RLinf/RPent/blob/161be6bfe7574c4b9770abd5b53617136127bb98/robots/robotwin/env_server.py#L159)；[qpos 执行](https://github.com/RLinf/RPent/blob/161be6bfe7574c4b9770abd5b53617136127bb98/robots/robotwin/primitives.py#L162)。需补前缀记录与重放入口 |
| agent 编写程序 | agent 调既有几何与运动接口，生成针对当前失败组的完整恢复程序 | [move_to](https://github.com/RLinf/RPent/blob/161be6bfe7574c4b9770abd5b53617136127bb98/robots/robotwin/primitives.py#L288)、[set_gripper](https://github.com/RLinf/RPent/blob/161be6bfe7574c4b9770abd5b53617136127bb98/robots/robotwin/primitives.py#L379)、[像素到世界坐标](https://github.com/RLinf/RPent/blob/161be6bfe7574c4b9770abd5b53617136127bb98/robots/robotwin/tools.py#L120)；程序运行入口为新增接线 |
| 专家技能复用 | 按诊断需要引用已有抓取、放置、位移函数 | [grasp_actor](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/envs/_base_task.py)、[place_actor](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/envs/_base_task.py)、[move_by_displacement](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/envs/_base_task.py)；完整任务专家按当前阶段拆用 |
| 程序验证 | 沿用 Appendix B 的逐步扩展；保存程序版本、起点和执行结果 | 原生成功判定来自 RoboTwin，例如 [A2B-left 的 check_success()](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/envs/place_a2b_left.py) |
| 动作数据 | 保存实际执行的 QPOS14，并保留来源：VLA 前缀／程序恢复／基座成功局 | 接在 `apply_qpos_updates` 或统一 native step 处；相机、状态、动作按同一执行时刻对齐 |
| 视觉指导 | 为有效恢复片段附当前子目标的点和短指令，接入同一绘图函数 | 这是本项目要学习的新输入，方案与[已有输入接线](02_EXISTING_STACK.md)一致；图像指导与动作示教分别有明确来源 |
| SFT | 使用已有 RLinf/OpenPI FM 训练入口，模型仍为 Sidney π0.5 | [训练链与数据契约](02_EXISTING_STACK.md)。动作格式、padding、norm、H50 先继承当前适配器 |

### 4. 必要适配的具体位置

1. **程序运行接口**：将 agent 生成的恢复程序连接到当前环境服务和已注册 primitive；程序、起点、回执关联到一次 attempt。沿用论文 Appendix B 的逻辑组织。
2. **状态前缀重放**：利用既有 exact-seed reset 与原生 step，保存并重放动作前缀；对重建点执行 Appendix A 所需的状态／观测对应。
3. **逐步训练数据**：现有工具边界日志用于诊断；SFT 数据从统一动作执行出口采集，保留实际执行的动作标签。
4. **视觉提示对应**：把 agent 当前要纠正的子目标转为图像标记与短文字，在输入端真正送入 VLA；这部分沿用本项目主干。
5. **动作空间转换**：原论文 OSC 扰动的单位与本地绝对关节 QPOS14 不同。接线时按当前动作契约落实对应变换；不把 0.03／0.02 直接当作关节弧度。
6. **训练参数来源**：继续读本地生效 SFT 配置确定 π0.5 可训练模块与两卡 batch；论文 Table 2 提供其 π0 实验数值，不替代当前模型配置。

本片段只补充主干的来源和接线位置；未启动数据采集、程序探索或训练。

## 9. G.2 细读后：两个点怎样构成完整指挥

2026-12-02 重新读取官方 PDF 全文并渲染原图。主接口见 [Fig.8，p.12](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=12)，算法见 [G.2，pp.102–104](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102)。本地原文摘页与原图保存在 `exports/visual-steering-1202/private/gr00t2-g2/`。

**主干应是“当前子任务文字＋动作臂＋抓放点＋阶段结束反馈”。** 两点负责目标物与目的地；一段抓、搬、放的运动仍交给策略。先把这套闭环落实，再考虑更丰富的路径表达。

| 细项 | 已证实的 G.2 做法 | 当前实现与最少处理 |
|---|---|---|
| 每步指令 | 文字明确动作臂；YAM 使用 `use the <arm> arm to ...`（p.104 Table 21） | smoke 提示已补动作臂；已生成训练数据原样保留 canonical prompts，未新增动作臂文字。在线使用完整的带臂子指令。A2B 一次抓放本身可以是一条子任务。 |
| 两点的语义 | 抓点是本步骤的抓取事件位置；持物后仍保留前次抓点（p.103） | 离线 `relabel_g2.py` 已按事件配对；在线 agent 的续步提示应明确保留这一抓点，不能把它自动改成移动中物体的新中心。 |
| 当前相机输入 | 当前动作臂、当前场景相机帧；抓圆、放十字，左品红右青（p.102） | 共享 `visual_guidance.py` 已对齐；原双腕图、动作和归一化继续复用。 |
| 何时重新规划 | 释放事件、完成检查器或45秒无步骤结束；agent 决定继续/重做/重排/结束（p.103） | 当前 `pi05_act` 在一次调用内保持点，执行指定 chunks 后返回。释放触发交还 agent 尚未实现；建议在正式闭环沿用原 H50 边界接入此反馈。 |
| 哪个触发优先有实证 | YAM 长程435次步骤结束查询中，418次由夹爪事件触发，17次由45秒触发；checker用于没有释放的步骤（pp.106–107） | A2B 先接已有夹爪状态的释放反馈；不为本任务新加一个常驻检查模型。 |
| 训练语言 | 有子任务标注就使用，否则用整任务（p.103） | 当前canonical A2B使用原整任务文字，保留原动作，仅头图加点。 |
| 学习输入接口 | 同示教分别训练有点与无点 checkpoint（p.103） | raw/marked两份相同100局、14,800帧已生成；本轮仅用marked＋完整文字，从Sidney权重做一次原FM SFT。 |

原文未定与本地选择分列：

| 项目 | 原文给到的精度 | 本地选择 |
|---|---|---|
| 夹爪阈值 | Table 21 只写 gripper opening | RoboTwin 的0/1开合值用0.5中点；写入 manifest，不称为论文参数。 |
| 离散事件帧 | 没规定释放样本本帧是否仍绘旧点 | 保留当前 inclusive 规则：release_frame 作为释放动作端点仍画该对，后续帧切下一对或清点；这是已选定的本地边界。 |
| 末端位置原点 | 只写 end-effector position | 按本机器人源码将记录 EEF 转 TCP；12cm来自 RoboTwin 源码，不是 G.2 数值。 |
| 步内重定位 | 未给逐帧追踪/重新定位频率 | 当前调用中固定像素点，重画到新帧；A2B相机固定，训练用同事件世界点投影。 |
| 点的外观数值 | Fig.8可见圆/十字的黑色轮廓；正文未给半径、线宽或RGBA | 12月3日按Fig.8相机子图实测可见性选定：640×480参照r12/半长20/彩线宽7/黑边5，训练与推理共用。彩圆占图宽3.9%、十字6.4%；Fig.8实测为3.5–4.2%/5.6–6.7%。这些是图像测量与本工程选择，非作者超参数；旧数据保留，新样式另存版本。 |

**G.2 的仿真版本另列。** [p.107 LIBERO实验](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=107)使用较早的“时间着色末端路径＋下一次抓或放的圆点”，由仿真状态计算标记，测试时没有 agent。它为更丰富的运动表达提供直接先例；当前双点闭环以真实机器人主线为依据，路径版作为独立后续分支。原文没有给出该路径的采样数、时间颜色函数和在线 agent 生成协议。

## 10. 两卡 SFT 的实际 dtype 适配

这是项目源码接入修复，不属于 GR00T 2 或 HINT 方法改动。优化配方、FM损失、样本和预算保持已选配置。

| 证据位置 | 实际行为 | 最小适配 |
|---|---|---|
| OpenPI `pi0_pytorch.py` L328、365–373；RLinf `openpi_action_model.py` 原L401 | actions/noise构造FP32目标；原前向将suffix转FP32，再调用action_out_proj与逐元素MSE | 保留原计算与MSE调用。 |
| 当前FSDP BF16 compute与 `cast_forward_inputs` | 包装后的action_out_proj接收并输出BF16；与上述FP32目标在原MSE反向处冲突，slot03已有真实trace | 仅本任务get_model分支给action_out_proj输出加可微 `.float()` hook，使MSE两侧FP32。 |
| RLinf `config.py` L501–503 | validator禁止FSDP mixed_precision与amp_autocast同时开启 | 继续使用BF16 compute＋FP32 master，不另开全模型AMP。 |
| 实际`gemma_pytorch.py`训练forward | FSDP/SFT入口的检查点配置为false，但Gemma expert内部重新启用gradient checkpointing | 沿用上游实际行为；两步GPU验收已覆盖此路径。 |
| RLinf get_model原加载逻辑；PI0Pytorch构造时precision=config.dtype | 构造后的存储dtype与加载后的BF16 cast均可能量化FP32 checkpoint | 仅本任务full_weights分支load前model.float、load后跳过BF16；base初始化和普通推理dtype保持。 |
| 实际`gemma_pytorch.py`构造HF PaliGemma；`private/checkpoint-aliases.out` | HF默认tie embedding/lm_head；CP2两键分开且不相等，采样最大差8.940696716e-8 | full_weights加载前分离这一alias，分别恢复保存的两键；base safetensors路径不改。 |
| [PyTorch AMP算子表](https://docs.pytorch.org/docs/2.15/amp.html#cuda-ops-that-can-autocast-to-float32) | MSE属于FP32执行算子 | 这里只取损失边界的数值依据，没有修改损失定义。 |

补丁在 `training/apply_runtime_patches.py`；纯CPU复现入口为 `training/verify_mse_dtype.py`。两卡已完成两次真实更新、CP2 full与两rank分片保存及namespace清理；实际get_model的CPU重载通过813项dtype、shape和值精确相等检查：[最终回执](../../../exports/visual-steering-1202/public/checkpoint-reload.json)。原FM损失与训练循环保持。

训练后推理复用本隔离RLinf的修复factory，分别恢复embedding/head保存值，再按既有推理dtype运行。正式视觉SFT尚未开始，当前顺序为视觉采集/恢复 → 一份joint、一次50k SFT → 50任务前后评价 → FP32终点GRPO → 原EXPO/RLT；正式输出在 `/data2/chenyiteng/visual-steering-20261202`，短测CP2留原 `/data`。
