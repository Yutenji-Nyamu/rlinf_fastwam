# 阶段观察、定位与一条恢复示教

当前只训练**视觉提示＋整任务目标/当前子指令的一个 π0.5 SFT 分支**，面向RoboTwin全部50任务。推理已跑通真实Codex注册常驻监视函数；数据侧已接同子任务固定路径和细粒度语言。总入口仍为 [04 实现树](04_BASELINE_AND_ENGINEERING_TREE.md)。

## B1：agent 写监视函数，VLA 持续执行，触发才召回 agent

主干采用 [Code-as-Monitor §3.1、§3.3](https://arxiv.org/html/2412.04455v2#S3.SS3)：VLM 为当前子目标生成一次监视代码，后续用当前几何位置、历史轨迹和 NumPy 关系计算持续检查，满足召回条件才停止策略并返回原因。论文用 CoTracker 更新约束元素；本轮先使用现有机器人反馈，并允许函数按需读取当前原始头图。论文中约束函数 False 表示违约；本接口把该事件转换为 **`trigger=True` 召回 agent**，普通 `False` 则继续执行。

[ReKep 主循环](https://github.com/huangwl18/ReKep/blob/main/main.py) 同样反复执行已生成的约束函数，违约时回退阶段并重新求轨迹；[Inner Monologue](https://research.google/pubs/innermonologue-embodied-reasoning-through-planning-with-language-models/) 把执行反馈写入语言上下文供下一次规划。本轮函数常驻和低开销检查的直接依据是 Code-as-Monitor；触发后的观察与再规划沿 RPent 原 agent 循环。

实现位于 [agent_tools.py](../../../exports/visual-steering-1202/inference/agent_tools.py)：

| 工具 | 输入 | 执行方式 |
|---|---|---|
| `register_monitor` | `code`、名字；可选 `include_head_rgb` | 编译并保存 `monitor(ctx)`，为该函数保留 `memory` |
| `run_monitored_policy` | 完整 `instruction`、`guidance`；可选执行预算 `max_chunks` | 一次工具调用里连续执行原 `pi05_act(chunks=1,use_length=50)`；每块后只运行监视函数，False 直接继续 |
| `observe_stage` | 无 | 读取当前原生状态和夹爪反馈 |

`ctx` 提供动作块前后机器人状态、块内逐动作 `per_step`、原生状态、累计动作数、块号、已用时间和函数自己的 `memory`。设置 `include_head_rgb=True` 才读取当前头图。函数返回 `{"trigger": True, "reason": "..."}` 后，工具返回原因，原 Toolkit 提供新观测，agent 决定继续、修正步骤或结束。原生成功/终止也直接结束调用。**监视函数与该工具循环不调用高层模型，False直接继续原VLA；`max_chunks` 只是明确指定的短测预算。** 同一子步骤保持原文字、参考路径与可选抓放点，持物后也保留原抓点。

```python
register_monitor(code=agent_written_monitor, name="current_subtask")
run_monitored_policy(instruction=current_instruction, guidance=current_guidance)
```

[G.2 p.103](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=103) 的释放与45秒事件在 [g2_monitor_example.py](../../../exports/visual-steering-1202/inference/g2_monitor_example.py) 中作为可注册函数示例。夹爪阈值沿本批数据的 `≤0.5 → >0.5`；释放与时间均在原 H50 边界读取。当前主接口不内置45秒召回，也不自动调用 VLM 完成判断。

复用接点是现有 [`Toolkit.execute_tool`](https://github.com/RLinf/RPent/blob/d712902bf7f037bb0855f5f36e23fbaecd37b458/rpent/tools/toolkit.py) 的独占调度与执行捕获，以及原语已有取消检查。新版 [`RoboTwinEnvClient._record_qpos_history`](https://github.com/RLinf/RPent/blob/d712902bf7f037bb0855f5f36e23fbaecd37b458/robots/robotwin/env_client.py) 提供逐动作 `qpos_target14`；旧链由本批显式采集补丁提供同一反馈。

安装：`python inference/apply_agent_tools_patch.py --repo <已接线checkout>`，运行时设置 `RPENT_VISUAL_STAGE_TOOLS=1`。补丁同时给原 system prompt 增加监视函数用法。针对性 CPU 命令为 `python -m pytest tests/unit_tests/robots/robotwin/test_guided_stage_tools.py -q`；覆盖常驻函数连续False再触发、False超过45秒仍继续、真实原语的逐动作释放反馈和原有定位契约。

旧链真实执行可在原行为命令上添加 `--monitor-code-file <函数文件>`，单次连续调用仍逐块保存原图、标记输入和实际动作。真实 agent 注册与被召回走原 `agent_smoke.py --smoke-prompt-file <agent_monitor_smoke_prompt.txt>` 和已验收 Codex 参数。两条实际回合均已完成：

| 回合 | 实际执行 | 监视与结果 |
|---|---|---|
| 固定释放监视函数 | 146动作、3个chunk，执行区间55.576秒 | 三次判断False / False / True；释放触发，原生成功 |
| Codex自行注册监视函数 | 同任务/seed，146动作、3个chunk | agent查看初始图、选点、调用`register_monitor`，一次`run_monitored_policy`返回释放事件，再看新图与状态并结束；原生成功 |

真实agent使用`gpt-6.1-sol`，本次选择左臂、抓点`(173,126)`和放点`(113,185)`；`finish.episode_status.eval_success=true`，整回合记录152.5秒。完整工具顺序与原生回执见 [agent-monitor-transcript.json](../../../exports/visual-steering-1202/public/agent-monitor-transcript.json)。

在新版原 Toolkit 内，每个内部 H50 分别进入 `CapturingEnvClient.prediction()`，每次 `_execute()` 逐条登记动作及前后观测，外层工具只概括首尾；对应 [`env_capture.py`](https://github.com/RLinf/RPent/blob/d712902bf7f037bb0855f5f36e23fbaecd37b458/rpent/session/env_capture.py)。旧独立入口使用已开启的原生逐动作落盘记录。

## C1：把定位能力交给 agent 按需调用

`ground_head(query=...)` 读取当前原始头图，调用已有 [`GroundingAgent.ground(image_bytes, query)`](https://github.com/RLinf/RPent/blob/d712902bf7f037bb0855f5f36e23fbaecd37b458/components/models/molmo/grounding_agent.py)，返回 `found`、原图 `[u,v]`、图像尺寸和来源动作步号。它只选可见点，执行臂、抓取对象和落点的语义仍由主 agent 决定。

设置 `RPENT_GROUNDING_MODEL=codex:gpt-6.1-sol` 才注册这个工具。组件沿现有官方 Codex 认证和客户端入口；没有重写定位模型、代理或服务生命周期。

后续需要分割时可接已有 [`Sam3Client.segment`](https://github.com/RLinf/RPent/blob/d712902bf7f037bb0855f5f36e23fbaecd37b458/components/models/sam3/client.py)。它接收文字或一个正点，返回 mask/box/score；其点顺序是 `[row,col]`，从本接口 `[u,v]` 转成 `[v,u]`。SAM 产生物体区域；主 agent 决定区域对应哪一步。当前 `ground_head` 不依赖 SAM 服务。

## B2：采一条程序接管的成功示教

主线沿 [Agentic-Teacher §3.1–3.3、Appendix A–D](https://arxiv.org/html/2611.17394v1)：保留基座执行前缀，选介入状态，以程序接管；记录真实执行动作，由环境标记成功，再接回同一动作监督。任务组织与论文细项见 [07](07_RECOVERY_SANDBOX_PLAN.md) 和 [08](08_RECIPE_SOURCE_MATRIX.md)。

更细的对应是：Appendix A 指定阶段入口或故障邻域、重放前缀并核对恢复后的状态/观察；Appendix B 执行不可变程序副本，依据原生成功、剩余任务完成和程序无错误验收；Appendix C 分开记录名义动作、噪声与实际执行动作，把成功修复段接到 VLA 前缀；Appendix D 从修复前基座做 SFT。

最短复用链为：

```text
保存失败回合的 QPOS14 前缀、seed、任务、介入帧
 → env.reset()（原固定 seed）
 → env.chunk_step(prefix, action_type="qpos")
 → 看实际恢复后的三图与状态
 → agent 调原 move_to / set_gripper / release
 → apply_qpos_updates → env.step(action_type="qpos")
 → 逐步记录三图、state14、实际提交的 action14、来源与原生结果
 → 原生 eval_success=true 后标为成功续接
 → 专家抓放事件重标 → 同一个视觉＋文字 SFT 数据入口
```

原 [reset](https://github.com/Yutenji-Nyamu/rpent_robotwin_lingbotvla/blob/3d2d6798855e7be1c7d88d49730a98653c26ab76/robots/robotwin/env_server.py) 显式使用本回合固定 seed；[move_to](https://github.com/Yutenji-Nyamu/rpent_robotwin_lingbotvla/blob/3d2d6798855e7be1c7d88d49730a98653c26ab76/robots/robotwin/primitives.py) 通过 `env.plan_arm_path` 生成关节路径，`apply_qpos_updates` 组合完整左右臂 QPOS14 后逐步执行。教师不需要另造控制器。

| 所用部署 | 原有记录能力 | 本条示教的接法 |
|---|---|---|
| 已在线跑通的旧 RPent | `per_step` 有原生状态；`return_all_frames` 保存头图；末帧有完整机器人状态 | 在原 `rlinf_env.chunk_step` 动作循环增加显式开启的逐步采集：动作前 `task.get_obs()` 与 `_robot_state()`、实际 `action`、动作后的原生结果；原执行和 reset 不变 |
| 新版 RPent | [`_capture_robotwin_call`](https://github.com/RLinf/RPent/blob/d712902bf7f037bb0855f5f36e23fbaecd37b458/robots/robotwin/toolkit.py) 已保存 before/after 观测、实际动作与 per-step result | 复用 `CapturingEnvClient`；策略段与教师原语段分别记来源，再按同一 QPOS 数据合同导出 |

一次采集至少保留：任务/seed、介入位置、前缀动作、教师程序与工具参数、逐步三图/state/action、阶段文字、执行臂、夹爪/TCP/相机标定、每步原生结果和最终成功标记。抓放点继续由 [现有事件与投影实现](../../../exports/visual-steering-1202/data/relabel_g2.py) 产生；训练更新仍走 [现有训练入口](../../../exports/visual-steering-1202/training/README.md)。

### 本轮可运行入口

1. 在已验收旧 RPent 独立分支应用 [apply_old_capture_patch.py](../../../exports/visual-steering-1202/inference/apply_old_capture_patch.py)。只有显式设置 `RPENT_RECOVERY_RECORD_DIR` 才记录样本；原生循环逐动作写三图、state、实际 action、执行后状态与头相机标定。
2. [behavior_smoke_argv.json](../../../exports/visual-steering-1202/inference/behavior_smoke_argv.json) 是完整现机参数：固定之前真实 agent 的指令与双点，最多 8 个 H50，原生成功则提前结束。每块输出图像/状态/结果；策略 RPC 保留标记输入；原生逐步记录保存动作。执行前沿原 slot 注入已验收计算/图形环境。
3. 从实际图像中选择要修复的状态与前缀长度 `N`。将同一命令的 `--max-policy-chunks 8` 换为 `--replay-source-run <behavior目录>`，加入 `--teacher-script <待提交程序路径> --replay-prefix-steps N --teacher-wait-seconds 180`。此模式复用原 `_init_runtime(components={"env"})`，只重放已保存动作；到介入点后保存 `replay-entry-head.png`、`replay-entry-geometry.npz` 和 `ready-for-teacher.json`。
4. [generate_teacher_program.py](../../../exports/visual-steering-1202/inference/generate_teacher_program.py) 读取该真实 snapshot、原 A2B 任务源码，通过现有 Codex SDK `gpt-6.1-sol/xhigh` 生成 `recover(primitives)` 候选及`recovery_instruction`。运行参数为 `--snapshot-dir <本次恢复目录> --task-source <原任务py> --output <候选py>`。我们读取候选后，按实际场景修正必要代码，先提交同名JSON再提交程序。teacher段用当前纠正指令，另存`original_instruction`和语言来源。程序复用原生 `move_to/set_gripper/release`，运行副本固定保存；最终原生成功才标为成功候选。

### 已采得的受控扰动恢复

本轮 `place_a2b_left/demo_clean/seed100000` 的基座执行在147动作取得原生成功，保存为 reference。恢复入口从它的真实持物帧接入受控扰动：选择前缀长度 `N`，重放到该状态，调用原 `release(arm="left")`，看实际新观察，再由教师恢复。

**已取得一条真实成功的受控扰动恢复示教。** attempt1的服务器Codex请求在150秒超时，没有使用其候选；随后由根窗口Codex依据实际drop图像、成功reference的63/142动作及原专家几何写出教师程序，在slot07执行并取得原生成功。实际执行为 **重放100动作＋主动开爪10动作＋教师1193动作＝1303动作**，回执见 [recovery-example-1203.json](../../../exports/visual-steering-1202/public/recovery-example-1203.json)，图像见 [恢复示教预览](../../../exports/visual-steering-1202/public/recovery-example-1203.png)。

训练样本仅导出成功的teacher段：1193帧，包含三路图像、动作前state、实际action及具体恢复语言“用左臂重新抓起掉落的蓝色肥皂，抬起并放到绿色玩具车左侧，再开爪”。原整任务保存在`Task goal`，纠正指令进入`Current instruction`。教师段从原生动作计数110开始；以该段0起始帧号计，447帧为抓事件，1190帧为放事件，1191/1193帧带标记。

这1193帧已转为LeRobot v2.1并通过原RLinf→OpenPI loader：三路图像各`[1,3,224,224]`，state为`[1,32]`，动作目标为`[1,50,32]`，`finite_batch=true`，沿用Sidney原mean/std。[实际加载回执](../../../exports/visual-steering-1202/public/recovery-loader.json) 保存数据根与统计SHA。

计数按公开JSON的`actual_execution_counts`读取。旧receipt中的`policy_actions=147`及`policy_status`来自成功reference；此次恢复只重放其中100步，没有再请求VLA。后续driver已分别写`policy_status_source`、`reference_policy_actions`和`replayed_policy_actions`，本条真实轨迹与旧原始receipt保持原值。

采数逻辑来自 [RACER §III-B.2 Failure Recovery Augmentation](https://arxiv.org/html/2409.14674v1#S3.SS2.SSS2)：在对齐、抓取或释放关键帧以截断高斯扰动专家动作，通过实际环境执行形成偏离，用专家纠正，抓放阶段可加入中间 waypoint，再重放整局并按任务成功筛选。本项目在 RoboTwin 上选用原开爪原语作为具体扰动，沿用它的10动作默认值；这条记录明确标为 **controlled perturbation recovery**。[LIBERO-RECOVER Appendix D.3](https://arxiv.org/html/2609.05178v4#A4.SS3) 另说明用仿真动作驱动夹爪开闭并稳定状态的起态构造方式，其用途是恢复评测。

在上面的 replay 命令增加 `--perturbation-script <controlled_release_left.py>` 即可。入口 [controlled_release_left.py](../../../exports/visual-steering-1202/inference/controlled_release_left.py) 只调用原 `release`；driver 保存原程序副本与哈希，把全部扰动动作写入独立 `perturbation` 段，**在扰动执行后**生成教师的 `replay-entry` 图像/几何。教师逐步记录仍在 `teacher` 段。训练导出选择成功纠正段，扰动动作保留为来源记录。

同一 GPU 短测中的监视执行侧可使用 `--monitor-code-file <release_monitor_example.py>`：注册 [这段函数](../../../exports/visual-steering-1202/inference/release_monitor_example.py) 后，原 VLA 持续跑，只有实际逐动作夹爪反馈出现开爪过阈值才触发；没有时间或块计数触发。真实 agent 测试使用 [agent_monitor_smoke_prompt.txt](../../../exports/visual-steering-1202/inference/agent_monitor_smoke_prompt.txt)，由当前 Codex agent 自己注册该类函数，触发后读取新观测与原生结果。

记录中的 `requested_policy_guidance` 保存先前 agent 的原图坐标来源；训练标记仍从此次实际 TCP/夹爪事件、当前相机 K/外参重新投影生成。记录采用原生图像尺寸，随后由现有数据转换器统一训练图像。

## C2：路径已接线，mask保留为区域接口

抓放双点表达“哪里抓、哪里放”，路径表达中间经过的位置，mask表达目标区域。当前50任务主干已采用**同一语义子任务的固定TCP参考路径＋可选抓放事件点**；子任务切换时再换参考路径与当前指令。它对应[G.2 p.107路径接口](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=107)及Action-Sketcher同子任务共享草图的组织方式，细项见 [08](08_RECIPE_SOURCE_MATRIX.md) 与 [12](12_ROBOTWIN50_DATA_AND_LABELS.md)。

数据和在线推理均经过共享的`visual_guidance.render_guidance`，再分发到 [visual_path_guidance.py](../../../exports/visual-steering-1202/inference/visual_path_guidance.py)。agent提交`schema: robotwin50-guidance-v1`及`paths:[{arm:"left"|"right",uv:[[u0,v0],...]}]`：路径点按期望时间排列，坐标仍为当前原始头图像素；双臂各一条，可附实际抓放点、框或方向箭头。

**v3联合样例已真实生成并通过OpenPI loader：2局464帧。** A2B左episode0为153帧、3段当前指令；stack2 episode0为311帧、2段颜色/堆叠指令，同子任务内参考路径固定。native/canonical状态误差为0，[样本回执](../../../exports/visual-steering-1202/public/joint-samples.json)与[实际loader回执](../../../exports/visual-steering-1202/public/joint-loader.json)保存了结果；三路图像为`[1,3,224,224]`，state为`[1,32]`，动作目标为`[1,50,32]`，沿Sidney原统计。

mask仍可由现有SAM组件按需产生区域；将它作为训练条件时，按HINT/VP-VLA的阶段与目标定义组织对应标签。当前落地的是上述路径、可选事件和当前语言这一条共同输入链。

实现边界与尚待实测部分集中在 [RESEARCH_CAVEATS](RESEARCH_CAVEATS.md)。
