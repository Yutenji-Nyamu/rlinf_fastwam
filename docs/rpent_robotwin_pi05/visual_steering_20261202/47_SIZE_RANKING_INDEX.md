# 尺寸排序实验索引

- [策略噪声与评测成绩口径](106_EVAL_NOISE_AND_REPORTING.md) · [训练加速索引](107_TRAINING_SPEED_INDEX.md) · [推理和仿真评测加速索引](108_EVALUATION_SPEED_INDEX.md)

## 正在执行

- [槽 2 的三项 30k 训练、换段与回退、192 局评测](113_SLOT2_PRIVILEGED_SORTING.md)

- [成功判定频率](111_SORTING_SCORE_FREQUENCY.md) · [排序门控求导](112_SORTING_GATE_BACKWARD.md) · [公开权重目录](71_SIDNEY_INFERENCE_BACKUP.md)

- [本轮排序完整回合与服务器回执](109_SORTING_SIMULATOR_TRIALS.md) · [256 行双卡主存对照与反向开销](110_SORTING_TRAINING_MEMORY.md)

- [当前固定种子、权重顺序和物品放柜任务](104_TRAIN_ORIGIN_AND_QUEUE.md) · [评测与训练逐层计时、同轨迹验证和采用结果](105_EVALUATION_AND_TRAINING_TIMING.md)

- [42,200 步断点的 256 行四项双卡实测、重算耗时及正式采用结果](100_PROMPT256_BOUNDARY_TRIAL.md)

- [12 月 10 日最新队列、学习率尾点和 480 局实际执行的动作长度](98_MUON_QUEUE_AND_ACTION_HORIZON.md) · [整步耗时排名、末层与同步实测](99_SFT_STEP_COST_AND_TRIALS.md)

- 12 月 10 日中午：[各阶段预计完成时间及 256 行训练现场耗时](96_QUEUE_ETA_AND_TRAINING_PROFILE.md) · [学习率、两张提示表的实际更新与调参建议](97_PROMPT256_LEARNING_RATE.md)

- [首批五组正式 96 局成绩、同场景得失及 256 行训练进度](91_SORTING_QUEUE_FORECAST.md#12-月-10-日上午的正式成绩)

- [12 月 10 日存储预算、快慢盘保留策略](93_FAST_WORKING_AND_EVAL.md#12-月-10-日的存储预算) · [各项加速适用条件与对照](94_ACCELERATION_SCOPE_AND_MEASUREMENTS.md) · [现有三池、完整动作与图像覆盖](95_EXISTING_POOL_SNAPSHOT_261209.md)

- [快盘滚动存档、逐动作记录对照与完整更新计时](93_FAST_WORKING_AND_EVAL.md) · [训练加速经验](92_SORTING_ACCELERATION.md) · [八组正式评测的速度估算](91_SORTING_QUEUE_FORECAST.md)

- [双端软提示从哪些数开始训练](89_PROMPT_INITIALIZATION.md) · [冻结三相机特征的双卡对照与优化次序](90_FROZEN_VISUAL_CACHE.md) · [分阶段队列与用时估算](91_SORTING_QUEUE_FORECAST.md)

- [逐场固定的 96 对种子和指令](86_FIXED_EVALUATION_96.md) · [输入、软提示与动作怎样经过网络](87_PROMPT_NETWORK_DATAFLOW.md) · [训练耗时与优化取舍](88_SORTING_OPTIMIZATION_EVIDENCE.md)

- [正式评测场景、执行协议与排期记录](84_SORTING_PHASES_AND_COHORT.md)。首批五组已完成，[32 行 40k 提示与原始基座已公开备份](71_SIDNEY_INFERENCE_BACKUP.md)。随后为 256 行 AdamW 和 256 行 Muon，各 50k 并分别评测。数据处理另排。
- [历次激活与存储策略](85_SORTING_MEMORY_AND_STORAGE.md) · [已迁移的实验](85_SORTING_MEMORY_AND_STORAGE.md#12-月-9-日的实际迁移清单) · [CSPD 对照](82_SORTING_QUEUE_AND_CSPD.md)
- [每万步耗时、内存、通信、存档](83_SORTING_SPEED_AND_SAVING.md) · [全程与尾段曲线](http://127.0.0.1:9045/size-loss-scales.html) · [数据及官方评测口径](80_SIZE_CLEAN_AND_PROMPT_DECISIONS.md)

## 实现与证据

- [256 行 Muon 的加速选择、时间构成和末层 50 行查询](101_PROMPT256_MUON_STEP_COST.md)
- [第二个任务的候选与全部 50 题四模型 clean 成绩](102_SECOND_TASK_CLEAN_COMPARISON.md)
- [192 局固定种子与原句、每条训练三份权重、历史成绩复用](103_FIXED_192_EVALUATION.md)

| 问题 | 入口 |
|---|---|
| 进度监视、错误召回、直接点与 SAM | [监视函数](52_SIZE_STAGE_MONITOR.md) · [SAM 对照](52A_SIZE_SAM.md) · [同局失败分析](57_PAIRED_HARNESS_REVIEW.md) |
| 整任务、子任务、标记与恢复提示 | [四槽依据](66_SIZE_PROMPT_SLOTS.md) · [50 条切成 150 段、推理切换](68_SIZE_SUBTASK_SWITCH.md) · [三池](51_SIZE_DATA_POOL.md) |
| 失败如何从当前阶段救回 | [恢复代码与案例簿](61_SIZE_RECOVERY_CASEBOOK.md) · [基座 137 条去重成功及 54 个失败入口](58_RAW_LOSS_AND_BASE_FEEDBACK.md) |
| 训练、评测和数据来源 | [训练入口](55_SIZE_TRAINING_RUNBOOK.md) · [多任务权重备份](71_SIDNEY_INFERENCE_BACKUP.md) · [冻结的逐场指令](74_SIZE_OFFICIAL_LANGUAGE.md) |
| 历史实验及决策 | [最初选题](44_SINGLE_TASK_PILOT.md) · [全参数及动作专家对照](59_SIZE_ACTION_EXPERT.md) · [早期评测队列](55_SIZE_EVALUATION_QUEUE.md) · [20k](67_SIZE_SORTING_20K.md) · [30k](77_SORTING_30K_AND_LANGUAGE.md) · [学习率与蒸馏经验](78_SORTING_LR_AND_DISTILLATION.md) |

当前动作专家的最新及最低 loss 大权重在 Data，历史归档、逐动作回放和千步软提示在 Data2。Git 保存代码、配置和汇总回执。
