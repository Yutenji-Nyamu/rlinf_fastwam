# Agent＋VLA：当前入口

12 月 9 日上午，四路中的动作专家、8 行和 32 行已达 30k，16 行在训。[实况、容量与学习率、官方 clean 评测及图像来源](80_SIZE_CLEAN_AND_PROMPT_DECISIONS.md) · [命令失败复盘](81_COMMAND_FAILURE_REVIEW.md)

当前尺寸排序四路统一 30,000 步。正式评测仍为基座和四个专家各跑裸模型、RPent 两组。[队列与五条官方指令](77_SORTING_30K_AND_LANGUAGE.md) · [学习率、参数量及 98.4% 的旧实验](78_SORTING_LR_AND_DISTILLATION.md) · [实测后台存档](79_SIZE_HOST_CHECKPOINT.md) · [四路 loss](http://127.0.0.1:9045/size-loss-scales.html)

评后留给用户的决定见[评后交接与分段数据](70_SORTING_REVIEW_AND_ARCHIVES.md)。[多任务权重与推理代码备份](71_SIDNEY_INFERENCE_BACKUP.md) · [一步训练怎样耗时](72_SFT_STEP_AND_COST.md) · [与作者 5 万步的比较](73_SIDNEY_50K_COMPARISON.md)

前次预算见[四路专家及评后回收](67_SIZE_SORTING_20K.md)、[50 条示教分段和四层推理切换](68_SIZE_SUBTASK_SWITCH.md)、[正式训练提速与主存实测](69_SIZE_TRAINING_MEMORY.md)。[50 条分段实图](http://127.0.0.1:9045/size-subtask-gallery.html)

尺寸排序的[恢复阶段与成败记录](61_SIZE_RECOVERY_CASEBOOK.md)、[四项训练的逐步 loss](62_SIZE_TRAINING_LOSS.md)、[一万步队列与存储](63_SIZE_QUEUE_AND_STORAGE.md)和[整条实验索引](47_SIZE_RANKING_INDEX.md)。

12 月 8 日新增[四类真实失败的经验复用](61_SIZE_RECOVERY_CASEBOOK.md)、[四层软提示的分段训练与切换依据](66_SIZE_PROMPT_SLOTS.md)、[双卡训练时间与重算对照](64_SIZE_SFT_TIMING.md)。[两轮需求与交付进度](65_SIZE_DELIVERY_AND_QUEUE.md)

**单任务为按尺寸排列三块积木。** 同一 Sidney 起点、同一批 50 条 clean，先训练一个动作专家和 8、16、32 行三个排序软提示。四路均用 B32 训练到 30,000 步，分别评裸跑和 RPent 后回收数据。指导训练待议。[训练与排期](59_SIZE_ACTION_EXPERT.md) · [三池](51_SIZE_DATA_POOL.md) · [恢复失败实况与服务器 Codex 选择](60_SIZE_RECOVERY_AND_MODEL_CHOICE.md)

**12 月 7 日已暂停造数和服务器 Codex。** 初始 3,200 场全部结束。1,912 条自然成功，真实失败救回 100 条，185 次设施跳过。当前断点、发布与接续从这三页进入。

深圳 1 机 5、6 卡在 12:43 启动了单独的瓶子任务 GRPO，从原 Dojo 权重重训，采用终点奖励。[配置与运行回执](33_EXPERT_RELEASE_AND_QUEUE.md)

- [断点、各类数量、三块盘的存储位置](41_FREEZE_AND_DATA_INVENTORY.md)
- [官方动作从哪一阶段接手，近期恢复为什么失败](42_STAGE_AWARE_RECOVERY.md)
- [100 条完整恢复数据如何下载、读一帧、续接工作](43_RECOVERY_PACKAGE_AND_RESUME.md)

[公开恢复数据集](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Recoveries) · [公开专家数据集](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Steering) · [本地轨迹与关键帧](http://127.0.0.1:9045/)

## 断点以前的实验和交付

失败恢复先用官方任务动作与仿真真值，规则接不了再由服务器 Codex 写程序。一次跨任务复查找到了共用的返回值错误，追回一条被漏计的双耳锅成功轨迹，并开始复跑受影响的旧程序。[恢复的三层分工、成功率和具体失败](40_RECOVERY_LAYERS_20261207.md) · [挂杯、罐子、盖章的官方程序及回执](39_RECOVERY_ITERATION_MUG.md)

为什么真实失败难救回，以及修了哪些流程，见[恢复结果与复测](38_RECOVERY_FAILURE_EVIDENCE.md)。[单独看按尺寸排积木的 4 × 4 图](http://127.0.0.1:9045/blocks-ranking-size-100062-4x4.png)

50 个任务的完整专家数据已公开，共 2,500 条、549,787 帧、22.17 GiB，含全部三相机原图。[ModelScope 完整专家数据](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Steering) · [发布与下载验证](36_DATA_RELEASE_AND_CLOUD.md)

本地轨迹页有 30 条新采样例，共 12,973 帧。16 条自然成功、14 条成功恢复均已走通训练读取。双耳锅可看到单手托住到两手抬起的完整过程，盖章可看到抓取、移动、放下到松爪。[双耳锅](http://127.0.0.1:9045/?source=recovered&task=lift_pot#seed-100015) · [盖章](http://127.0.0.1:9045/?source=recovered&task=stamp_seal#seed-100049) · [反复扫码](http://127.0.0.1:9045/?source=natural&task=scan_object#seed-100004) · [标注与复核](37_COLLECTED_CONTACT_REVIEW.md)

数据从哪来、agent 思考时是否录帧、恢复怎样用代码和计费，见[35 采集与恢复实测](35_DATA_AND_AGENT_AUDIT.md)。GitHub 已有哪些、ModelScope 整包有多大、何时纳入新数据，见[36 发布清单](36_DATA_RELEASE_AND_CLOUD.md)。

**一份视觉＋细语言数据，一次 π0.5 SFT，覆盖 RoboTwin50。** 2,500 条官方专家轨迹全部通过当前复核，549,787 帧可用。新增数据标注、交互复核及联合版发布完成后做正式 SFT。[下载专家数据](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/robotwin50-expert-visual-v0.1.1) · [数据和队列](33_EXPERT_RELEASE_AND_QUEUE.md)

[本地轨迹网页](http://127.0.0.1:9045/?task=adjust_bottle) · [两条真实失败恢复](http://127.0.0.1:9045/recovery/) · [采集状态与GRPO曲线](http://127.0.0.1:9045/status.html)。每任务3条不同质轨迹，多帧并排；全部图片在E盘，无需登录。

**当前先修数据语义：点表示 agent 要求的高层目标，抓取执行后清旧圆点，放置完成后清旧十字。** 锤子指方块、倒桶指大桶开口、面包指锅内中心；不把普通抬手轨迹画成任务目标。

专家另外换样 54 条覆盖 50 任务。新采已换样复查 16 条自然成功与 9 条成功恢复。扫码盒面的目标点、重抓锤柄的起始帧和闹钟接触点均已修订。[换样与实际修订](37_COLLECTED_CONTACT_REVIEW.md) · [专家抽查](32_RANDOM_REVIEW_AND_CONTACT_FIXES.md)

| 想了解什么 | 入口 |
|---|---|
| 本轮所有要求、已交付和还在跑的事 | [21 交付核对](21_DELIVERY_20261205.md) |
| 点标哪里、谁决定语义、谁计算坐标 | [22 标注与复核](22_POINT_SEMANTICS_AND_REVIEW.md) |
| agent、监视、成功/失败采集、恢复、一次训练 | [23 完整工作链](23_DATA_AGENT_COLLECTION_AND_TRAINING.md) |
| 额度、模型档位、真实工作过程 | [24 用量与选择](24_CODEX_QUOTA_AND_MODEL_CHOICES.md) |
| 别人已经发布哪些RoboTwin/RoboDojo标签 | [25 可用数据](25_RELEASED_ANNOTATED_DATA.md) |
| 每个任务的圆点和十字各指什么 | [26 全50任务语义表](26_TASK_POINT_CONTRACTS.md) |
| 这次为什么标错、怎样一起修、哪些还没验证 | [29 高层目标修订](29_TASK_GOAL_REVISION_1205.md) |
| 真实推理怎样清旧点、监视函数怎样召回agent | [30 在线指挥](30_INFERENCE_POINT_CONTRACT.md) |
| 原数据怎样变成标签、看图反馈、再生成与训练数据 | [31 完整复核循环](31_PIPELINE_REVIEW_LOOP.md) |
| 随机换样本、麦克风/扫码/叠块、颜色和初标旧规则 | [32 本轮检查与修订](32_RANDOM_REVIEW_AND_CONTACT_FIXES.md) |
| 为什么现在16环境、仿真API能提供哪些点 | [28 显存与几何实证](28_PARALLEL_MEMORY_AND_GEOMETRY.md) |
| 训练参数和多任务配方依据 | [09 训练与多任务](09_TRAINING_AND_MULTITASK.md) |
| GRPO退步线索与下一项终点奖励 | [19 GRPO诊断](19_GRPO_TERMINAL_REWARD_REVIEW.md) |

内部接续用[27](27_INTERNAL_HANDOFF_20261205.md)，不作为用户必读材料。三组实图审查：[01–17](audit_1205/TASKS_01_17.md)、[18–34](audit_1205/TASKS_18_34.md)、[35–50](audit_1205/TASKS_35_50.md)。原研究想法见[01](01_USER_IDEAS.md)，来源矩阵见[08](08_RECIPE_SOURCE_MATRIX.md)，[11](11_INPUT_OUTPUT_EXAMPLES.md)保留历史输入输出，当前接口以22／26／30为准。研究边界集中在RESEARCH_CAVEATS。
