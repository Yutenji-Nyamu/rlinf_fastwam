# 在线指挥：点表达当前目标，执行后清掉旧点

本轮修正针对真实采集入口，保持原任务、π0.5 输入、H50 执行和 agent 自写常驻监视函数。推理中的点与新版数据使用同一高层含义：圆点指出当前要操作的部位；十字指出下一项交互的目的地或作用位置。

## 为什么之前会错

`natural_collection_prompt.txt` 仍以抓点／释放点解释所有任务；`monitor_prompt()` 还明确要求抓住以后保留原抓点。`run_monitored_policy()` 又把第一次的整份 guidance 原样用于后续 H50。因此即使 agent 没有重新调用，已经消费的点也会一直进入模型。离线标注侧若再用末端中间姿态补十字，就会出现锤柄、锅柄附近的漂浮目标，背离推理时 agent 要表达的任务意图。

## 当前约定

| 项目 | 具体做法 |
|---|---|
| 输入语言 | 保留 `Task goal` 完整原任务；`Current instruction` 只写当前步骤、对象、手臂、方向和完成条件。 |
| 圆点 `source` | 当前要抓或操作的部位。抓住后的原位置不继续作为下一阶段的目标。 |
| 十字 `target` | 锤子指向方块敲击面，面包指向锅内部中心，倒垃圾指向接收桶口。十字不要求松手，也不替代物体姿态要求。 |
| 颜色与形状 | GR00T 2 的左臂洋红、右臂青色，圆与十字；不加轨迹线。符号外观及原文依据见 [08](08_RECIPE_SOURCE_MATRIX.md)。 |
| 画外位置 | 原始 UV 保留；圆或十字在边缘显示，并用文字说明方向。边缘不是物体位置或终点。没有定位依据时不虚构精确坐标。 |
| 阶段更新 | agent 根据新观察给整份新 guidance，不合并已完成阶段的点；方向和转动继续用语言说明。 |

高层作用目标和抓取后清源点是本项目按用户意图做的接口调整，不把它们写成 GR00T 2 原文的全部做法。原文已持物时保留抓点的协议记录仍保存在来源表。

## H50 内部如何继续执行

`run_monitored_policy` 保存当前 guidance；每个 H50 执行后读取原有逐动作夹爪反馈，再准备下一个 H50 的图像：

1. 本次真实发生 `>0.5 → <=0.5`，清掉该臂已经消费的 source。仅仅初始夹爪闭合，不清点。
2. 后续发生 `<=0.5 → >0.5`，清掉该臂剩余目标。若新阶段仍有待抓 source，这次张开视为抓前准备，保留该阶段点。
3. 另一个手臂的点保持。块内先开后关也逐动作识别，不只看最终状态。
4. 当前 guidance 和本块清点事件传给 monitor；monitor 返回 false 就直接继续 VLA，返回 true 才召回 agent。清点本身不增加模型调用。

夹爪转换只表示抓取尝试执行过，用于管理提示的生命周期，不能证明已经持物。抓空、掉落由 monitor 与新观察判断；任务是否成功仍取原生 `eval_success`。离线数据还可用核实后的 `verified_events`，不要把在线闭爪信号写成同等级的持物证据。未注册的旧 `pi05_stage` 和历史单对抓放接口保留为旧验收材料；正式采集使用 `gr00t2-points-v1` 的 `event_points`。

## 代码与验收

- 真实入口：`natural_failure_pipeline.py` → `agent_smoke.py --smoke-prompt-file natural_collection_prompt.txt`。
- 提示与生命周期：`inference/agent_tools.py` 的 `monitor_prompt`、`retire_executed_points`、`run_monitored_policy`。
- 展示与越界坐标：共享 `inference/visual_guidance.py`；本页不另建绘图器。
- 聚焦用例：`inference/test_agent_tools.py` 新增三项，覆盖清源点、释放清目标、左右臂独立、块内转换、初始闭爪／抓前张开和输入不被修改。测试由深圳服务器执行；本地未运行项目测试。

部署沿现有 `inference/apply_agent_tools_patch.py --repo <RPent目录>`。新 episode 会重新读采集提示；已经启动的 agent 需要等其当前回合结束或重启相应工作进程，才会导入新工具代码。服务器聚焦命令：`python -m pytest -q tests/unit_tests/robots/robotwin/test_guided_stage_tools.py`。
