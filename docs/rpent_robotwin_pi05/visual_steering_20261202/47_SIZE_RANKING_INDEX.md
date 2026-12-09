# 尺寸排序实验索引

## 正在执行

- [现行训练及 14 组配对评测](82_SORTING_QUEUE_AND_CSPD.md)。同一官方 clean 50 条，动作专家 50k，32 行与两种 64 行 40k，8/16 行 30k。评完续瓶子 GRPO，数据处理单独等待安排。
- [每万步耗时、内存、通信、存档](83_SORTING_SPEED_AND_SAVING.md) · [全程与尾段曲线](http://127.0.0.1:9045/size-loss-scales.html) · [数据及官方评测口径](80_SIZE_CLEAN_AND_PROMPT_DECISIONS.md)

## 实现与证据

| 问题 | 入口 |
|---|---|
| 进度监视、错误召回、直接点与 SAM | [监视函数](52_SIZE_STAGE_MONITOR.md) · [SAM 对照](52A_SIZE_SAM.md) · [同局失败分析](57_PAIRED_HARNESS_REVIEW.md) |
| 整任务、子任务、标记与恢复提示 | [四槽依据](66_SIZE_PROMPT_SLOTS.md) · [50 条切成 150 段、推理切换](68_SIZE_SUBTASK_SWITCH.md) · [三池](51_SIZE_DATA_POOL.md) |
| 失败如何从当前阶段救回 | [恢复代码与案例簿](61_SIZE_RECOVERY_CASEBOOK.md) · [基座 137 条去重成功及 54 个失败入口](58_RAW_LOSS_AND_BASE_FEEDBACK.md) |
| 训练、评测和数据来源 | [训练入口](55_SIZE_TRAINING_RUNBOOK.md) · [多任务权重备份](71_SIDNEY_INFERENCE_BACKUP.md) · [冻结的逐场指令](74_SIZE_OFFICIAL_LANGUAGE.md) |
| 历史实验及决策 | [最初选题](44_SINGLE_TASK_PILOT.md) · [全参数及动作专家对照](59_SIZE_ACTION_EXPERT.md) · [早期评测队列](55_SIZE_EVALUATION_QUEUE.md) · [20k](67_SIZE_SORTING_20K.md) · [30k](77_SORTING_30K_AND_LANGUAGE.md) · [学习率与蒸馏经验](78_SORTING_LR_AND_DISTILLATION.md) |

大权重和逐动作回放留在 Data2，Git 保存代码、配置和汇总回执。
