# RPent 执行一次尺寸排序时，谁看什么、谁能打断

这里的 harness 指把观察交给 agent、提供可调用工具、运行策略并送回执行结果的程序。检查了深圳部署分支、自然采集入口、实际模型输入回执和上游 RoboTwin 说明。上游提供 CLI、planner、每个机器人的 toolkit、仿真会话、模型适配、记录与终局。RoboTwin 默认文档接 LingBot，也支持 WAM。我们的首测保留这套调度，接 Sidney π0.5、图像和子指令传递、标点生命周期以及常驻 monitor。历史采集走 `rpent`，`rpent-latest` 是已适配的新上游分支。[RPent](https://github.com/RLinf/RPent) · [官方 RoboTwin 使用文档](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robotwin.html) · [本地接入](../../../exports/visual-steering-1202/inference/agent_smoke.py)

| 环节 | 已有推理行为 | 首测怎么用 |
|---|---|---|
| 看现场、下当前步骤 | agent 读取任务和现场相机图，输出完整任务、当前动作和臂、头图原始 UV 的 source / target 点 | 保留原始图和逐次实际指令。先用核准输入测 VLA，再换成 agent 输入。 |
| 找物、标点 | 指挥 agent 可直接从图选点。设了 `RPENT_GROUNDING_MODEL` 才注册 `ground_head`，它用 GroundingAgent 返回像素；SAM3 是独立可选组件。固定绘图函数叠左洋红、右青色，圆为抓持/接触部位，十字为到达/作用目标。 | 现有干净桌面先直接选点；物体被遮挡、颜色相近时，可让定位工具返回可见掩膜及不确定性。首测无须启动 SAM 服务。 |
| 跑动作 | 标记头图、两张原腕图、14 维关节/夹爪状态及当前文字送入 π0.5。10 次去噪，一次预测最多 50 步绝对关节动作；模型服务可以把不同环境的就绪请求合批。 | 保留 H50/M10、三相机、动作和归一化。一次 H50 内原生终局或动作上限可提早结束。 |
| 管理点和召回 | `register_monitor` 保存 agent 写的 `monitor(ctx)` 和记忆；`run_monitored_policy` 每执行一个 H50 后调用一次。false 就续跑，true 带原因和新图唤回 agent。块内逐动作夹爪转换会在下个块清掉已消费的点。预算耗尽和原生终局也会返回。 | 夹爪闭合记作一次抓取尝试；是否抓对需视觉证据。已有真实回合一次调用连续执行 146 步、3 个 H50，开爪才返回。[真实工具回执](../../../exports/visual-steering-1202/public/agent-monitor-tools.json) |
| 训练教师与评分 | 上游 toolkit 还可提供由深度反投影的 XYZ/世界图及直接动作。恢复教师另有物体位姿、接触、官方动作及成功判定。当前 monitor 上下文含 `episode_status.eval_success`，包装器也读取它来结束原生回合。 | 正式视觉条件限定 agent/monitor 输入到 RGB、可观测夹爪/关节、当前命令与历史。内部终止和离线打分独立读取真值；在线预测首抓、进度和纠错触发使用观测。深度服务、场景实体、真值成功不参与 agent 选点或监视决策。 |

实际抽查 8 个尺寸排序回合，服务器 Codex 共注册监视器 **8 次**，调用 `run_monitored_policy` **36 次**，调用 `sample_world_xyz` **4 次**；工具记录中没有 `ground_head` 或 SAM 调用。`sample_world_xyz` 查选定像素的同帧深度反投影坐标，`view_env_state` 提供三相机同步观测，`observe_stage` 还带原生状态。由此可知历史指挥用过 RGB-D 几何，不能标为严格 RGB。首测建议学生与指挥只消费 RGB 和本体反馈，教师单独用特权。现有标点图本身仍是二维视觉输入。[8 条回合工具计数](../../../exports/visual-steering-1202/public/size-first-commands-1207.json)

RPent 入口保留原提示拼装和工具派发，同时压缩回执。自然采集提示要求运动只通过 VLA，几何动作 primitives 留给恢复教师。严格视觉条件需要让运行时分别公开指挥工具与教师工具。原始模型输入回执位于模型预处理之前。[已部署监视工具](../../../exports/visual-steering-1202/inference/agent_tools.py) · [真实采集包装](../../../exports/visual-steering-1202/inference/agent_collect.py) · [当前点协议](30_INFERENCE_POINT_CONTRACT.md)

## 任务可以有多个监视条件

Tripwire 让 agent 随动作调用安装轻量程序，在控制步检查，必要时调用小视觉模型，触发时停止并返还观察。COMPASS 在开始时编译阶段和条件，结合夹爪、短距离抬升、头图/腕图给出真、假或未知，常规推进不需查询 agent；它还会连续修正动作。Code-as-Monitor 用跟踪的几何元素检查时空约束。这三者支持“让代码在执行过程中判断何时需要人或 agent 再看”。本轮选择 RPent 的块尾检查和有证据的召回，暂不加动作场修正。现有回放分辨率为每 50 步，不支持宣称控制步级响应。[Tripwire §3、附录 tripwire 程序](https://arxiv.org/html/2611.27182v1) · [COMPASS §3、附录](https://arxiv.org/html/2611.37941v1) · [Code-as-Monitor，CVPR 2025](https://zhoues.github.io/Code-as-Monitor/)

**以大积木先行为例**，agent 一开始给出阶段与目标。① 抓持阶段看指定积木是否随夹爪移动；其他积木先动且目标仍原位，可以召回。② 放置阶段看指定积木是否在十字附近受支撑、开爪后稳定；成功则轻量程序推进到下一块。③ 排列结束时看三块的次序和邻近关系，同时读取夹爪张开。单个视角遮挡返回未知，可先看腕图或下一帧，持续无进展才召回。有了阶段目标即可共享这几类函数，无需每个子动作都请 agent 重新看。两个位置阈值以官方三维判定作离线标定，在 RGB 中需结合透视、桌面坐标或图像中块宽；实际世界厘米阈值不能直接当像素用。[官方成功条件](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/blocks_ranking_size.py)

RLinf 当前 RoboTwin 封装把环境终止/成功转为奖励和逐局记录。此前 RoboDojo 瓶子实验的 `stages_live.py` 有分瓶、首次完成步等阶段日志。核对本次部署及任务源码时，尺寸排序只找到可直接调用的原生终局和分块搬运函数；没有找到现成的 **RGB 大块抓稳 / 到位** 判定。这两类视觉条件要自己标定。[RLinf RoboTwin 环境](https://github.com/RLinf/RLinf/tree/main/rlinf/envs/robotwin) · [瓶子实验的阶段统计与诊断](19_GRPO_TERMINAL_REWARD_REVIEW.md)

## 实测，用之前真实推理的 89 个首回合回放

同一份 CPU 代码读取原始头图，按实际 H50 时间顺序判断；结束帧不再报警。只有“其他积木先动”使用第一条指令真的圈选的点；目标改变时该首抓检查失效。报警函数收不到任务终局、物体位姿或未来帧。设施故障单列。表中数字是“某类首回合里，至少响过一次”的回合数。

| 任务 | 连续 3 段画面几乎不变：最终失败 / 总失败 | 同一规则：最终成功 / 总成功 | 同一首令下其他块先动：最终失败 / 最终成功 |
|---|---:|---:|---:|
| 尺寸排序 | 8 / 10 | 1 / 17 | 3 / 10，6 / 17 |
| 颜色排序 | 7 / 13 | 0 / 17 | 1 / 13，0 / 17 |
| 叠三块 | 11 / 27 | 0 / 5 | 0 / 27，0 / 5 |

第一版只需一个相邻块间隔静止，在尺寸排序成功回合 **13/17** 都会响。连续三个间隔后降至 **1/17**。对后来失败的 8 次停滞报警，首次报警在第 600–1,050 步；因此这是晚期补救，不能把整局覆盖数当早期预测率。尺寸排序 27 局中仅 14 局满足简易颜色定位的三块清晰、颜色可分及源点可绑定条件；另外 13 局首抓判定弃权。已单列固定种子奇偶以及双方都观察到的前 300 步结果。[完整逐局回执](../../../exports/visual-steering-1202/public/single-task-monitor-replay-1207.json) · [监视函数](../../../exports/visual-steering-1202/inference/block_progress_monitor.py) · [复放和制图](../../../exports/visual-steering-1202/ops/replay_single_task_monitors.py)

| 看过的种子 | 图中发生什么 | 由此调整 |
|---|---|---|
| 100062，失败后救回 | 源点在大橙块，机械臂先动小青块，第 100 步触发首抓检查；后面反复操作，整幅积木变化的停滞规则没有响。 | 保留与当前指令绑定的目标判断。 |
| 100021，原生成功 | 要拿大绿块，先拿了紫色小块，第 100 步报警。最终仍排好。 | 此次召回对指令遵循有价值；把所有“成功局报警”都计为误报会掩盖它。 |
| 100045，原生成功 | 深灰色小块已被搬动，彩色区域变化太少，停滞规则第 150 步误报。 | 该场景要用腕图或目标掩膜复核；纯彩色运动不足以证明没有动。 |
| 100049，最终失败 | 机械臂持续操作，块的位置和姿态变化，最终未排成；两类规则均漏报。 | 下一项应做“放后是否到正确槽、已排部分是否被碰乱”，给定参考图再标定。 |

[4 条案例的原始关键帧](../../../exports/visual-steering-1202/public/monitor-size-cases-1207.jpg)。首先试运行的是“明确错抓”与“持续停滞后复看”，保留触发理由。新候选只在出现对应漏报时加入。实测是 CPU 反事实回放，实际打断后的挽救率与召回次数需要配对在线验证。
