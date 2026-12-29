# 186 · 先复用已经跑过的 RPent

[历史工具和监视器](../../10_AGENT_TOOLS_AND_RECOVERY.md) · [原版运动工具](../../../../../exports/visual-steering-1202/inference/upstream/robots/robotwin/primitives.py#L312) · [项目扩展](../../../../../exports/visual-steering-1202/inference/agent_tools.py) · [分段接口对照](../astra186.md)

**直接控制首测优先走原 RPent。** 上层看三机位与双臂状态，调用移动或夹爪工具，环境负责规划、执行和原生判分。后续再接 X-GAR，单独比较同一批目标是否能少发几次。

## 跑过什么

| 场景 | 真实记录 |
|---|---|
| [锤击积木](../../../RESULTS.md) | GPT-6.1 Sol 通过 RPent 分三次调用 π₀.₅，执行 50＋50＋15 步成功。未调用直接移动原语。|
| [左手放置](../../../../../exports/visual-steering-1202/public/agent-monitor-transcript.json) | 同一模型选点、注册监视器，一次策略调用内部连做三段，146 步松手触发，原生成功，整局 152.5 秒。|
| [12 月 7 日冻结的 50 题](../../../../../exports/visual-steering-1202/public/data-freeze-by-task-1207.json) | 3,200 条记录中，185 条设施跳过。首次成功 1,912/3,015，占 63.4%。其余有效记录里 100 条后来经恢复成功。|

[旧采集](../../35_DATA_AND_AGENT_AUDIT.md)由上层给阶段指令与位置提示，π₀.₅ 执行。按[初次成功和实际尝试](../aux181_tasks.csv)看，抽屉 20/43，交接 22/64，提篮 40/64，双罐 42/64，扫码 16/64。抽屉另有 21 条设施跳过。新一轮 Astra 直接控制用[固定五题各 48 景](../x185/native48.json)，另记成绩。

## 第一版给上层哪些工具

| 工具 | 原先做法 | 首测 |
|---|---|---|
| `observe_stage` | 读时钟和夹爪反馈，常规观察提供图像 | 保留 |
| `move_to` | 世界系 EE 位置，单位米，四元数 wxyz 可省略。原生规划成功后转双臂关节动作。默认最多取 25 个路径点，传 0 保留完整路径 | 保留。规划失败且动作数为零时回传原因 |
| `rotate_wrist` | 绕世界 z 轴相对旋转，单位度，复用移动工具 | 保留 |
| `set_gripper`、`release` | 0 闭、1 开，默认 10 步线性调整 | 保留 |
| `finish` | 环境原生结果决定是否成功 | 保留 |
| `ground_head` | 单独定位头图可见点，有额外模型调用 | 按需单列 |
| `register_monitor`、`run_monitored_policy`、`pi05_stage` | 检查每个动作块内部的逐步反馈，触发才召回上层 | 留给策略协作组 |

[12 月实际入口](../../17_CURRENT_DELIVERY_20261204.md)使用服务器上的官方 SDK 和云端模型，网络代理只负责联网。PC 与服务器之间可用已有受控通道转送观察和结构化工具参数，模型运行位置与工具执行位置分别记录。RPent 的[规划器和工具](https://rpent.readthedocs.io/en/stable/rst_source/guides/configure_planner.html)也可分层复用。

## 本次核验

在带项目扩展的原 RPent 工作副本上重跑 [13 项 CPU 测试](../../../../../exports/visual-steering-1202/inference/test_agent_tools.py)，全部通过。PC 与服务器另做双向模拟，实际走原工具，环境、规划结果和上层回复使用固定测试数据。

- 10 次请求，9 张合成 PNG。从远端测试进程启动至最后一条回执约 0.97 秒，不含连接建立、模型推理和真实仿真。
- 常驻[松手监视器](../../../../../exports/visual-steering-1202/inference/g2_monitor_example.py)在两段共 100 步的反馈中识别出第 60 步短暂开爪，第二段结束时返回。
- 直接工具链依次执行移动 25、闭爪 10、旋转 25、松手 10 步，共 70 步。测试环境未判成功，上层申报成功时工具仍返回失败。

## Astra 真实选点和 RPent 工具回执

PC 官方 Codex 的最小联网探针得到 `ok`。随后用 `place_a2b_left` 的 100000 号初景做一次完整选点。目标是用左手把蓝色肥皂放在绿色玩具车左侧。

1. 服务器从旧实验记录读第 0 步。PC 逐像素核对已公开的[头图](../../../../../exports/visual-steering-1202/public/agent-original-head.png)、[左腕](../../../../../exports/visual-steering-1202/public/agent-left-wrist.png)、[右腕](../../../../../exports/visual-steering-1202/public/agent-right-wrist.png)，同时核对[14 维状态和原指令](../../../../../exports/visual-steering-1202/public/agent-numeric-example.json)。
2. PC 调用一次 Astra，指定使用旧版左手策略工具，让模型独立给出头图的抓取和放置像素。输入没有旧坐标或任务结果。策略工具和左臂已限定，未测工具选择。
3. 服务器在 CPU 上注册已有松手监视器，把两点交给 `run_monitored_policy → pi05_act`。策略输入收到的坐标与模型输出相同。标记改变 693 个头图像素，两台腕图、状态和指令不变。到策略推理入口即停止，本次没有执行物理动作。

| 320 × 240 头图，原点在左上角 | 抓取 [u,v] | 放置 [u,v] | 执行 |
|---|---|---|---|
| [旧成功局 GPT-6.1 Sol](../../../../../exports/visual-steering-1202/public/agent-monitor-tools.json) | [173,126] | [113,185] | 当时 146 步成功 |
| GPT-6.3 Astra 本次选点 | [173,125] | [111,187] | 已核对策略输入 |
| 两次选点间距 | 1 像素 | 2.83 像素 | 尚未测新坐标能否成功 |

单次选点的回执如下。耗时包括 PC 客户端启动，计时从已有连接上发起读取开始。

```json
{"source":"public-place_a2b_left-clean-100000-step0","views":3,"observation_s":0.859,"model":{"model":"gpt-6.3-astra","usage":{"input_tokens":9991,"cached_input_tokens":0,"cache_write_input_tokens":0,"output_tokens":35,"reasoning_output_tokens":0},"seconds":9.766,"calls":1},"action":{"tool":"run_monitored_policy","arm":"left","grasp":[173,125],"release":[111,187]},"receipt":{"policy_input":{"arm":"left","grasp":[173.0,125.0],"release":[111.0,187.0],"frame_id":"step_0"},"monitor":true,"head_changed_pixels":693,"head_hash":"20d36900e86335c66b076390b4357529f9dc73e28f8ca5e00b7eee37eca89230","wrist_and_state_equal":true,"simulator_steps":0,"termination":"before-policy-inference"},"receipt_s":0.156,"wall_s":10.859}
```

先跑抽屉单例，保留原句、原生判分、额外静置、实际工具调用、上层回合和整局耗时，再扩展到五题。187 用同一状态、同一组目标分别测直接执行和 X-GAR。评测初景与后续训练样本分开。
