# Agent＋VLA：当前入口

**一份视觉＋细语言数据，一次π0.5 SFT，覆盖RoboTwin50。** 5/6卡先做本主线；终点奖励GRPO排在SFT和50任务评价后。

[本地轨迹网页](http://127.0.0.1:9045/?task=adjust_bottle) · [两条真实失败恢复](http://127.0.0.1:9045/recovery/) · [采集状态与GRPO曲线](http://127.0.0.1:9045/status.html)。每任务3条不同质轨迹，多帧并排；全部图片在E盘，无需登录。

2026-12-05 14:17:22：自然成功380、真实失败成功恢复33、未恢复自然失败82、基础设施跳过74。原专家2500条初标齐；本轮目标复核692/2500。 正式SFT未启动。自然采集16环境/卡、恢复最多10环境/卡；每卡一份常驻模型。

| 想了解什么 | 入口 |
|---|---|
| 本轮所有要求、已交付和还在跑的事 | [21 交付核对](21_DELIVERY_20261205.md) |
| 点标哪里、谁决定语义、谁计算坐标 | [22 标注与复核](22_POINT_SEMANTICS_AND_REVIEW.md) |
| agent、监视、成功/失败采集、恢复、一次训练 | [23 完整工作链](23_DATA_AGENT_COLLECTION_AND_TRAINING.md) |
| 额度、模型档位、真实工作过程 | [24 用量与选择](24_CODEX_QUOTA_AND_MODEL_CHOICES.md) |
| 别人已经发布哪些RoboTwin/RoboDojo标签 | [25 可用数据](25_RELEASED_ANNOTATED_DATA.md) |
| 每个任务的圆点和十字各指什么 | [26 全50任务语义表](26_TASK_POINT_CONTRACTS.md) |
| 为什么现在16环境、仿真API能提供哪些点 | [28 显存与几何实证](28_PARALLEL_MEMORY_AND_GEOMETRY.md) |
| 训练参数和多任务配方依据 | [09 训练与多任务](09_TRAINING_AND_MULTITASK.md) |
| GRPO退步线索与下一项终点奖励 | [19 GRPO诊断](19_GRPO_TERMINAL_REWARD_REVIEW.md) |

内部接续用[27](27_INTERNAL_HANDOFF_20261205.md)，不作为用户必读材料。原研究想法见[01](01_USER_IDEAS.md)，来源矩阵见[08](08_RECIPE_SOURCE_MATRIX.md)，历史原始输入输出见[11](11_INPUT_OUTPUT_EXAMPLES.md)。研究边界集中在RESEARCH_CAVEATS。
