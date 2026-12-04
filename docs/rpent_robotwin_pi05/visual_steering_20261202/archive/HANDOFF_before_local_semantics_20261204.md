# 当前路由 · 深圳 1 机

本轮最新授权覆盖下文旧快照：展示采用本地HTML＋本地HTTP地址，不内嵌、不用Sites；标记统一圆=操作对象/抓持部位、十字=到达/放置/作用目标。检查全50任务、补调整瓶子终点并将锤击目标改十字；优化采集必要观测与并行，局部基础设施错误跳过/续跑、自然失败保留恢复。GRPO已获授权从原权重启动FP32＋终点1/0，保持256等其余配置，排在指令遵循采集/SFT/评价之后。

视觉语言主线：[统一交付](docs/rpent_robotwin_pi05/visual_steering_20261202/17_CURRENT_DELIVERY_20261204.md) · [标注/工具点](docs/rpent_robotwin_pi05/visual_steering_20261202/18_ANNOTATION_METHOD_AND_TOOL_POINTS.md)。GRPO已在完整CP47交卡；5/6先执行50任务×64自然回合、恢复、joint与一次B32/50k SFT。共享策略服务和RPC合批已实测；8环境/卡争用取图，已改2并恢复完整成功产出。2500标签齐，首批候选复查继续；新增9例已处理。样例为50任务×3轨迹，多帧并排，直接对话查看；新大预览缓存E盘。

现场入口：`/data/chenyiteng/deployment-20261202/visual-steering56/slot-11-visual-priority-1204/status.json`；数据根`/data2/chenyiteng/visual-steering-20261203/robotwin50`；采集完成量查各`natural-rollouts/*/seed-*/done.json`，标签/复查分别计数。剩余标注与复查续跑器在同数据根留launch/log。自然初始化不稳定、进程中断、策略失败已分别处理；不将受控掉落样例计入自然恢复。

GRPO：完整CP47保留；固定独评18/32→CP10 19/32→CP40 11/32，退步主要在后两瓶，KL/梯度没有持续爆涨。当前仍256/G8/噪声0.5/LR5e-6/每轮2更新，未改512。[最新曲线及逐局诊断](docs/rpent_robotwin_pi05/visual_steering_20261202/17_CURRENT_DELIVERY_20261204.md#6-grpo-为什么下降本轮找到什么)。旧CP70保护权重、旧完整CP154保留。

下一步：核对复查与自然采集新增回执，优先拿到真实失败→程序恢复样例；完成joint后一次SFT，接50任务评价，再回GRPO。用户提出终点奖励，已完成[单改奖励方案](docs/rpent_robotwin_pi05/visual_steering_20261202/19_GRPO_TERMINAL_REWARD_REVIEW.md)，未启动新GRPO或替换原CP47续训队列。Codex在服务器用本人专属CODEX_HOME，经已认证SDK调用云端；与桌面同账号，全机sudo检查未发现其他用户使用该认证目录或账号。

19:26快照：标签2500/2500，复查195（161条修订，含主窗口dump44），自然成功66。主窗口看150条轨迹总览；提锅／倾倒先纠正93局，再完成另7局读图修订，两任务各50局已处理。空杯4核实为真实TCP在头图外，丢瓶子30第二次空抓不造事件；9个例外全部处理。取图/动作/写盘约0.49/0.05/0.002秒；短任务约5.5分钟/局。新图源公开commit4655b0d；最终源码发布回执见部署results/published-sft.json。

此前完整状态与其他路由见[交卡前归档](docs/rpent_robotwin_pi05/visual_steering_20261202/archive/HANDOFF_before_visual_priority_20261204.md)。
