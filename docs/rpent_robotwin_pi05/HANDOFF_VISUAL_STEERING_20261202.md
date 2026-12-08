# 交接：用 RPent 指挥 RoboTwin 的多任务 π0.5

12 月 8 日晚，[交接决定](visual_steering_20261202/70_SORTING_REVIEW_AND_ARCHIVES.md)已改成处理评测数据后将双卡交还瓶子 GRPO，排序训练停在人工选择点。已封存[150 段官方示教](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Blocks-Ranking-Size-Subtasks)和[原作者权重与推理环境](visual_steering_20261202/71_SIDNEY_INFERENCE_BACKUP.md)。

当前以[四个 20k 排序专家](visual_steering_20261202/67_SIZE_SORTING_20K.md)为准。先训完四路，再跑八组正式评测，再登记及回收全部来源。指导训练待议。[三段数据与提示切换实测](visual_steering_20261202/68_SIZE_SUBTASK_SWITCH.md) · [正式训练提速及主存用途](visual_steering_20261202/69_SIZE_TRAINING_MEMORY.md)

12 月 8 日 17:22，四个排序专家中三个完成 10k，32 行已从 5k 续训。四类失败各新增一条真实恢复，累计 17/54；重算实测和四层软提示方案均已归档。[实验总索引](visual_steering_20261202/47_SIZE_RANKING_INDEX.md) · [交付与断点](visual_steering_20261202/65_SIZE_DELIVERY_AND_QUEUE.md)

12 月 8 日四个排序专家均完成 5,000 步，八项训练统一排至 10,000 步。动作专家已接续更新。[当前排期和存储](visual_steering_20261202/63_SIZE_QUEUE_AND_STORAGE.md)逐项曲线与 96 局结果见[训练记录](visual_steering_20261202/62_SIZE_TRAINING_LOSS.md)。教师的真实介入步、首次失效动作、有效修改及打包情况见[恢复案例簿](visual_steering_20261202/61_SIZE_RECOVERY_CASEBOOK.md)。

当前单任务选定按尺寸排三块积木。[基线、监视、数据池和两阶段提示的统一索引](visual_steering_20261202/47_SIZE_RANKING_INDEX.md)

第一阶段从 Sidney 多任务 π0.5 独立训练排序动作专家和三档排序软提示，各用相同的 50 条 clean。5、6 卡先完成这四项，再评测和回收。第二阶段四种指导训练共用同一批三池数据。八项各 10,000 步、B32。动作专家的最新和最低 loss 放 Data，每 1,000 步归档 Data2。[现行队列](visual_steering_20261202/59_SIZE_ACTION_EXPERT.md) · [恢复现场与模型实测](visual_steering_20261202/60_SIZE_RECOVERY_AND_MODEL_CHOICE.md)

基座两组各 96 局已完成，普通专家 2,000 步已训完。仅裸跑成功的 16 局已对齐动作和画面，其中 9 个真实首次纠正现场完成了有无指导的双分支仿真重放。[当前复盘与训练库存](visual_steering_20261202/57_PAIRED_HARNESS_REVIEW.md)

12 月 7 日的有效断点在[专题索引](visual_steering_20261202/00_INDEX.md)。造数与服务器 Codex 已暂停，100 条成功恢复单独发布，原始数据和未完成现场留在 Data2。

后续实现已收拢到[唯一实现总览](visual_steering_20261202/04_BASELINE_AND_ENGINEERING_TREE.md)，最新运行回执见[执行入口](../../exports/visual-steering-1202/README.md)，细项出处由[上下文索引](visual_steering_20261202/00_INDEX.md)定位。本页保留最初交接时的历史状态；当前任务、数据、训练与排期以总览及运行回执为准。

**用户目标**：研究高层 agent 已经知道该操作哪里时，怎样让低层 VLA 更听视觉标记的指挥。希望先看到冻结模型的实际表现，再判断增加带标记的示教、训练 VLA，能否改善动作。12 月 2 日交接时，用户要求先整理上下文，任务、数据量、训练配方与排期留给新窗口讨论。可用资源是深圳 1 机的物理 5、6 卡；本次交接没有占卡。

## 推理已经有了什么

2026-10-15 跑通 `Codex planner → RPent MCP → Sidney π0.5 → RoboTwin 2.0 → 环境反馈`。`beat_block_hammer / demo_randomized / seed 100000` 中，π0.5 连续执行 50、50、15 步，环境返回原生成功。115 步全部来自 π0.5。另一次 95 步的旧回合用的是 LingBot，并调用过其他动作原语。[本工程运行回执](RESULTS.md) · [固定版本与复用说明](REUSE.md) · [公开源码与证据](https://github.com/Yutenji-Nyamu/rpent_robotwin_lingbotvla/tree/3d2d6798855e7be1c7d88d49730a98653c26ab76/docs/robotwin_pi05)

执行器是 `SidneyXie/pi05_robotwin@e49e2ab6c11f07511573b67261bd129e88d0a416`，一份在 RoboTwin 多任务示教上训练的权重。它读头部、左腕、右腕三路 RGB 和 14 维关节状态，预测 50 步绝对关节动作，推理去噪 10 步。已有适配器处理相机顺序和权重配套的归一化。[模型卡](https://huggingface.co/SidneyXie/pi05_robotwin) · [适配器输入](../../local_scripts/rpent_pi05_20261015/pi05.py)

**视觉指导的断点在 π0.5 输入端。** 旧 `pi05_act(prompt=...)` 把调用提示写进日志；`policy_input()` 实际发送 `observation["task_language"]` 和三张原始相机图。此前的成功轨迹验证了调用和动作执行，视觉标记服从度仍待测。上游 RPent 的 RoboTwin `wam_act` 可借鉴它在一次策略调用中覆盖有效指令的做法；我们已有可用的 π0.5 后端。[旧工具定义](../../local_scripts/rpent_pi05_20261015/patch_adapter.py) · [上游工具实现](https://github.com/RLinf/RPent/blob/main/robots/robotwin/primitives.py#L246-L305)

## 之前讨论的“画图”指什么

旧讨论的原意是 **agent 看原相机图，选出目标和二维坐标；本地工具按固定样式画点，把标记图送进 VLA 的主相机入口**。例如 agent 指出“放到右边那个垫子”的像素位置，工具在该处画十字，π0.5 看带十字的头图和原始腕图，输出关节动作。工具调用可以写成代码；选完点之后的绘制只需一份固定实现。这样能分别看 agent 指对了哪里、VLA 实收什么图、手最终去了哪里。像素坐标应跟随同一帧及其缩放和裁剪。[10 月原讨论第 139、167 行](C:/Users/86136/Documents/seek/outputs/guidable_vla_research/09_RPENT_IMPLEMENTATION_AND_INTERFACES.md#L139)

## 新窗口可直接接着读

| 想了解什么 | 首选材料 | 可沿用的部分 |
|---|---|---|
| 视觉指挥怎样贯通推理、数据和训练 | [NVIDIA GR00T 2 白皮书，附录 G.2](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=103) · [项目图和视频](https://research.nvidia.com/labs/gear/gr00t-2/) | agent 提供抓放位置，主相机图上画抓点与放点；从已有示教的夹爪开合、末端位姿和相机投影生成训练标记，用原专家动作监督。原论文还给出等数据、等算力的语言与视觉对照。 |
| 点或框如何送到接收策略 | [VP-VLA](https://arxiv.org/abs/2603.22003) · [以前整理的逐样本讲解](C:/Users/86136/Documents/seek/outputs/cloud_vla_guidance_2026-10-14/20_VISUAL_PROMPT_TRAINING.md) | 高层找对象与位置，标记画进 RGB；论文还研究了辅助定位监督。 |
| 接收能力怎么单独测 | [INSIGHT Bench，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_INSIGHT_Bench_Towards_Grounded_IN-SItu_Guidance_for_Robotic_ManipulaTion_CVPR_2026_paper.html) | 评估场景中给出的引导有没有真正改变行为。当前讨论过的例子是同一开局只更换目标标记，记录最终放到哪。 |
| Agent 与 π0.5 如何分工 | [Boundary-Aware Policy Learning](https://arxiv.org/abs/2611.32238) | 参考高层编排与低层策略训练的分工；其训练对象是操作技能的交接与接触阶段。 |
| 本地训练可从哪看起 | [现有双卡 RoboTwin π0.5 SFT 配置](../../worktrees/pi05-observer-n39-20261024/examples/sft/config/robotwin_sft_openpi_pi05.yaml) | 有三相机、H50、14 维动作与双卡配置。模板中是通用模型和数据路径，带标记数据及 Sidney 权重的训练尚未在此任务验收。 |

**待讨论的问题**：基座与调用链已有实物证据；双目标任务、标记格式、专家标签来源和两卡训练设置尚未定。候选例子是基于 `move_pillbottle_pad` 的双垫变体，原任务只有一瓶一垫。若采用同场景 A/B，两种指令要各有对应的专家动作和成功判定。还要区分用仿真真值点测 VLA 与用真实 agent 点测全系统。当前没有新训练结果。[RoboTwin 官方任务源码](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/move_pillbottle_pad.py)
