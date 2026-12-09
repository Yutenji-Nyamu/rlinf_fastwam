# 尺寸排序实验 · 从监视到训练

**12 月 9 日更新**　四项各 30k，之后原基座两组与专家八组均评 96 局、回收数据、接瓶子 GRPO。[最新决策](77_SORTING_30K_AND_LANGUAGE.md) · [四条曲线和学习率依据](78_SORTING_LR_AND_DISTILLATION.md) · [后台存档](79_SIZE_HOST_CHECKPOINT.md)

**当前执行**　[四路 30k 进度、下一组对照提案和官方评测差别](80_SIZE_CLEAN_AND_PROMPT_DECISIONS.md)。[50 条如何切成 150 个物体段，四槽推理怎么切](68_SIZE_SUBTASK_SWITCH.md) · [正式训练的速度和显存](69_SIZE_TRAINING_MEMORY.md) · [分段实图](http://127.0.0.1:9045/size-subtask-gallery.html)

12 月 8 日更新了[两轮交付与剩余工作](65_SIZE_DELIVERY_AND_QUEUE.md)、[每步 SFT 耗时与优化依据](64_SIZE_SFT_TIMING.md)、[逐案恢复与教师代码](61_SIZE_RECOVERY_CASEBOOK.md)、[队列和两盘留档](63_SIZE_QUEUE_AND_STORAGE.md)与[逐步 loss 和尾段曲线](62_SIZE_TRAINING_LOSS.md)。

最新专题给出[四类新现场如何救回](61_SIZE_RECOVERY_CASEBOOK.md#12-月-8-日把已有做法用于四个新现场)和[整任务、子任务、遵循、恢复四层软提示的训练与切换](66_SIZE_PROMPT_SLOTS.md)。

目标是让机器人把三个积木排对。它自己做得顺利时，全程保持原策略。出现可定位的异常时，视觉监视器才唤回 agent，看新图、给新的阶段指令和操作点。

| 顺序 | 看什么 | 记录 |
|---|---|---|
| 1 | 官方成功条件、进度判断、何时唤回。真实失败和成功分别回放，再做在线召回 | [监视器逻辑与实测](52_SIZE_STAGE_MONITOR.md) · [直接点与 SAM 同图实测](52A_SIZE_SAM.md) |
| 2 | 同一批新建的 96 个初景，原多任务 π0.5 裸跑和开启 harness 各一次。成功多少、哪些局救回、哪些局受干预后反而失败 | [执行队列、参数与原始证据](55_SIZE_EVALUATION_QUEUE.md) |
| 3 | 单任务专家。共用 Sidney 和官方 50 条 clean，分别只训动作专家或只训双端 8、16、32 行排序提示。四项各续至 20,000 步，全部完成后用最终权重分别评裸跑与 RPent | [队列与参数](59_SIZE_ACTION_EXPERT.md) · [训练入口](55_SIZE_TRAINING_RUNBOOK.md) |
| 4 | 基座及训练后的正式评测都回收。所有完成组先登记。先将自然成功制作原图与标记两版，再按已有恢复方法处理真实失败 | [回收实现](56_SIZE_FEEDBACK_AND_FIT.md) · [采样及入训边界](51_SIZE_DATA_POOL.md) |
| 5 | 后续指导训练待议。子任务标记按块登记，已实现四槽运行时框架 | [三池](51_SIZE_DATA_POOL.md) · [提示实现与先例](50_SIZE_SOFT_PROMPTS.md) · [恢复实测](60_SIZE_RECOVERY_AND_MODEL_CHOICE.md) |

深圳 1 机的 5、6 卡优先完成这条队列，瓶子终点奖励 GRPO 已在完整 CP10 交卡。大轨迹、权重和逐动作真值放 Data2，Git 保留代码、轻量验收和说明。

12 月 7 日，主动监视通过在线验收后，基座两组分别从零运行初景 384000–384095。裸跑排对 72/96，开启 harness 排对 66/96。56 局两组都成功，16 局仅裸跑成功，10 局仅 harness 成功，14 局两组都失败。harness 在 21 局里发出 58 次纠正，最终排对 2 局。剩余 75 局沿整任务指令运行，排对 64 局。双卡已接续普通排序专家训练。[本地四帧对照](http://127.0.0.1:9045/size-monitor-live-1207.html) · [离线实图页](../../../exports/visual-steering-1202/public/size-monitor-live-1207.html) · [逐项结果](../../../exports/visual-steering-1202/public/size-paired96-summary.json)

前期 [选题与已有成绩](44_SINGLE_TASK_PILOT.md)、[旧工具和首抓回放](48_SIZE_MONITOR_EVIDENCE.md) 保留作对照。终局允许任意合法取块顺序，只有 agent 明确点名某块时才评分这次指令遵循。

全参数 2,000 步留作历史实验。现行整任务专家两卡合计 B32，每项 20,000 步。基座 192 次执行去重为 54 个恢复入口、137 条自然成功，第一阶段四种专家评测后的数据汇入同一轮。[首轮回收](58_RAW_LOSS_AND_BASE_FEEDBACK.md) · [纠正发生前后](57_PAIRED_HARNESS_REVIEW.md)
