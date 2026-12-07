# 尺寸排序实验 · 从监视到训练

目标是让机器人把三个积木排对。它自己做得顺利时，全程保持原策略。出现可定位的异常时，视觉监视器才唤回 agent，看新图、给新的阶段指令和操作点。

| 顺序 | 看什么 | 记录 |
|---|---|---|
| 1 | 官方成功条件、进度判断、何时唤回。真实失败和成功分别回放，再做在线召回 | [监视器逻辑与实测](52_SIZE_STAGE_MONITOR.md) · [直接点与 SAM 同图实测](52A_SIZE_SAM.md) |
| 2 | 同 128 个初景，原多任务 π0.5 裸跑和开启 harness 各一次。成功多少、哪些局救回、哪些局受干预后反而失败 | [执行队列、参数与原始证据](55_SIZE_EVALUATION_QUEUE.md) |
| 3 | 官方 50 条 clean 拟合一个普通排序专家。独立场景选存档，再测裸跑与 harness | [两阶段训练](49_SIZE_BASELINE_AND_DATA.md) · [真实训练及重载验收](55_SIZE_TRAINING_RUNBOOK.md) |
| 4 | 专家在额外场景出错，由特权教师从实际阶段纠正。原始、标记、成功恢复三池等比例训练指导能力 | [本轮纠正流程](51A_SIZE_DEV_RECOVERY.md) · [采样及入训边界](51_SIZE_DATA_POOL.md) · [恢复经验](42_STAGE_AWARE_RECOVERY.md) |
| 5 | 冻结同一基座，依次学排序提示、指导提示，试双端 8、16、32 行 | [参数、CSPD 代码与 π0.5 的直接先例](50_SIZE_SOFT_PROMPTS.md) |

深圳 1 机的 5、6 卡优先完成这条队列，瓶子终点奖励 GRPO 已在完整 CP10 交卡。大轨迹、权重和逐动作真值放 Data2，Git 保留代码、轻量验收和说明。

12 月 7 日 17:17，主动监视通过在线验收。6 个新增开发场景中，4 局零干预成功，另 2 局都报警并收到纠正，最终仍失败。正式 A/B 已从基座裸跑开始。[本地四帧对照](http://127.0.0.1:9045/size-monitor-live-1207.html) · [可离线打开的 HTML](../../../exports/visual-steering-1202/public/size-monitor-live-1207.html) · [运行快照](../../../exports/visual-steering-1202/public/size-queue-status-1207.json)

前期 [选题与已有成绩](44_SINGLE_TASK_PILOT.md)、[旧工具和首抓回放](48_SIZE_MONITOR_EVIDENCE.md) 保留作对照。终局允许任意合法取块顺序，只有 agent 明确点名某块时才评分这次指令遵循。
