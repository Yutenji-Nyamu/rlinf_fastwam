# 从真实现象，看推理输入与联合训练样例

**原多任务 π0.5 已收到清晰的视觉标记；但把释放十字从小车左边移到右边后，两次执行仍都把肥皂移到小车左侧。右侧十字在这次对照中没有被遵循。** 下面先看真实输入／结果，再看准备教给模型的子任务文字与视觉路径。

## 1. 同图、同文字，只换释放十字

![同图同文字，只改变释放十字：两次实际最终观测](../../../exports/visual-steering-1202/public/marker-follow-pair.png)

两次均从 `place_a2b_left / demo_clean / seed=100000` 开始，使用**尚未进行本项目 SFT 的原 Sidney 多任务 π0.5**。实际送到模型的文字完全相同：

```text
Using the left arm, pick up the blue soap and place it at the marked release cross.
```

| 输入／结果 | 左侧十字 | 右侧十字 |
|---|---|---|
| 动作臂、抓取圆点 | `left`，`[174,126]` | 相同 |
| 释放十字 | `[110,188]` | `[230,188]` |
| 实际执行 | 147 个 QPOS14 动作 | 147 个 QPOS14 动作 |
| 最终图中肥皂位置 | 绿色小车左侧 | 绿色小车左侧，未到右侧十字 |
| 原生 A2B-left 判定 | `eval_success=true` | `eval_success=true` |

坐标属于 **320×240 原头图像素**。两次初始原图 PNG 的 SHA256 相同，均以 `92d36e9f92ba…` 开头；首个实际 RPC 的 **文字、state、双腕图逐项完全相同，标记头图仅880个像素位置不同**。原生成功判断对应环境的“放左边”任务，因此右侧请求同时出现“原生任务成功、十字未遵循”。完整请求、样式与输入核对见 [marker-follow-1203.json](../../../exports/visual-steering-1202/public/marker-follow-1203.json)。

```text
原图＋任务 → agent 给 instruction / arm / 点或路径
          → 标记头图＋原双腕图＋原 state＋instruction
          → π0.5 的 H50 动作块 → 执行原 QPOS14 → 新观测
```

实际 RPC 头图形状为 `[1,240,320,3]`、双腕为 `[1,2,240,320,3]`、state 为 `[1,14]`。14维依次是左臂6关节＋左夹爪、右臂6关节＋右夹爪；夹爪0闭、1开。后续训练使用下面的真实联合输入，学习文字／标记与专家动作之间的对应。

## 2. 新联合训练样例：子任务文字＋路径＋事件点

`joint-v3` 已生成 **A2B 153帧／3个语义段＋stack_blocks_two 311帧／2个语义段**。每帧文字包含原任务目标和当前子任务；头图加入该子任务的 TCP 路径与适用的抓／放点，双腕图、原 state 和专家 action 保持原值。两条记录的 state 对齐最大误差均为0，state/action 与原 canonical 数据逐值一致。

### A2B：右臂移动粉色小车

每行从左到右是**原头图、联合标记头图、该帧实际保存的当前指令**。右臂路径为蓝→青色，抓取圆和释放十字为青色。

![joint-v3 A2B：原图、路径与事件点、当前子任务指令](../../../exports/visual-steering-1202/public/joint-place_a2b_left.png)

| 帧段 | 当前子任务 | 视觉提示 |
|---|---|---|
| 0–58 | 接近并抓住粉色小车 | 本段接近路径＋抓取圆点 |
| 59–140 | 提起小车，移到手机左侧并放置 | 本段搬运路径＋原抓取圆点＋释放十字 |
| 141–152 | 张开并保持右夹爪打开 | TCP 基本停在原处，开爪；没有抬升动作 |

例如第 **59帧**实际训练文本为：

```text
Task goal: With the right arm, position the pink car with purple windows left of the metallic phone with glass screen front.
Current instruction: Use the right arm to lift the pink car, move it to the left of the metallic phone with the glass screen, and place it there.
```

文字描述整段搬运任务；该帧首个专家动作仍继续夹紧，右夹爪由 `state=0.396985` 到 `action=0.321608`。模型学习标记头图、双腕图、state 和这段文字到原 H50 动作块的映射。

### Stack blocks two：先红块，再绿块

这条示教两段都用左臂：**0–141帧把红块放到底座位置，142–310帧把绿块放到红块上**，路径采用洋红色系，事件点为洋红色。第142帧实际文字是 `Use the left arm to place the green block on the red block.`

![joint-v3 叠两块：红块子任务和绿块子任务](../../../exports/visual-steering-1202/public/joint-stack_blocks_two.png)

**同一子任务共享固定参考路径，切换子任务才更换。** 路径取该段真实 TCP 序列，按时间采样并投影到头图；屏幕外的点留空，不跨空段连线。这复用 [Action-Sketcher C.3](https://arxiv.org/html/2601.01618v1#A3.SS3)“同子任务动作共享参考草图”的组织方式；TCP路径与共享RGB接口是本项目实现。完整训练文字、state/action、路径和事件点见 [joint-samples.json](../../../exports/visual-steering-1202/public/joint-samples.json)。

### 恢复样例：提前开爪后，重新抓取并放置

这是**主动提前开爪构造的受控扰动恢复**：回放成功参考的前100动作，执行10个开爪动作让肥皂掉落，再由 teacher 程序执行1193动作完成纠正，最终原生成功。本次程序由本窗口 Codex 根据真实掉落图和成功参考第63／142动作编写，在服务器实际执行。

![受控开爪、真实纠正结果，以及导出的teacher训练输入](../../../exports/visual-steering-1202/public/recovery-example-1203.png)

导出的训练集只包含 **1193条 teacher 样本**。每条用该动作执行前的图像／state，配实际执行的 action14；抓取与释放事件位于 teacher 第447／1190帧，用实录 TCP 和相机标定生成图中的点。实际训练文字为：

```text
Task goal: Using the left arm, move the blue soap for hand washing left of the small green toycar.
Current instruction: Regrasp the fallen blue soap with the left arm, lift it, and place it to the left of the green toy car; then open the gripper.
```

该样例已转换为 LeRobot，并由真实 OpenPI loader 读入：三相机各224×224、state补到32维、动作块为H50×32，沿用原mean/std。[样例、文字与动作](../../../exports/visual-steering-1202/public/recovery-example-1203.json) · [loader回执](../../../exports/visual-steering-1202/public/recovery-loader.json)。

## 3. Agent 怎样连续执行：真实常驻 monitor

这是另一次“把肥皂放到小车左侧”的回合。Codex 看图选点 `[173,126] / [113,185]`，写出并注册一个 `monitor(ctx)`：检查逐动作夹爪反馈；出现从 `≤0.5` 到 `>0.5` 的开爪转变时返回 `trigger=True`，其余返回 `False`。

```text
register_monitor(code=...) → 一次 run_monitored_policy(max_chunks=8)
                         → 连续执行146动作／3个H50块
                         → 开爪触发 → agent看新观测 → observe_stage → finish
```

本次策略调用约 **53秒**（内部计时52.814秒），检查3次，触发 `gripper_open_transition`；新观测的原生判定为 **`eval_success=true`**。`max_chunks=8` 是本次预算，实际用了3块。监视函数常驻在执行端，每块后读已记录的逐动作反馈，普通继续执行不再请求大模型。

可直接查看 [agent实际写的完整Python](../../../exports/visual-steering-1202/public/agent-written-monitor.py)、[工具参数与返回值](../../../exports/visual-steering-1202/public/agent-monitor-tools.json)和[Codex调用记录](../../../exports/visual-steering-1202/public/agent-monitor-transcript.json)。

## 4. 标记大小：模型实际收到的224图

左列为旧尺寸，右列为加粗加黑边后的新尺寸；点坐标相同。三行分别是训练 episode0 的第0、58帧及推理初景。图像经过服务器实际 `ResizeImages → Observation.from_dict → preprocess_observation_pytorch`；上下黑边来自等比例缩放补边。第1节的左右十字对照已采用新尺寸。

![实际OpenPI 224输入：旧标记与新标记](../../../exports/visual-steering-1202/public/marker-224-openpi.png)

新默认在640×480上为圆半径 **12**／十字半长 **20**／线宽 **7**／黑边 **5**，320×240按比例取整为 **6/10/4/3**。尺寸参照 [GR00T 2 Figure 8](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=12) 原图比例：彩色圆直径约占图宽3.5–4.2%，十字跨度约5.6–6.7%；这些是图像测量与本项目取值。训练和推理共用绘图函数。

## 5. 历史记录：最初接线与旧100局双点版

### 12月2日单块50动作接线

最初 Codex 使用环境原文 `Using the left arm, move the blue soap for hand washing left of the small green toycar.`，选 `left / grasp=[174,126] / release=[110,188]`，调用一次 `pi05_act(chunks=1,use_length=50)` 后 finish。50步已执行完，任务尚未完成，`eval_success=false`。

| agent原头图 | 模型实收标记头图 | 50动作后 |
|---|---|---|
| ![原图](../../../exports/visual-steering-1202/public/agent-original-head.png) | ![实收头图](../../../exports/visual-steering-1202/public/agent-policy-head.png) | ![50动作后](../../../exports/visual-steering-1202/public/agent-after-head.png) |

[左腕输入](../../../exports/visual-steering-1202/public/agent-left-wrist.png)／[右腕输入](../../../exports/visual-steering-1202/public/agent-right-wrist.png)与state逐数组核对均未改变。[完整数值](../../../exports/visual-steering-1202/public/agent-numeric-example.json) · [接线回执](../../../exports/visual-steering-1202/public/agent-wiring-evidence.json)。随后沿同一完整“放左侧”文字和旧小标记重跑，**147动作原生成功**：[过程图](../../../exports/visual-steering-1202/public/behavior-147-actions.png)。

### 旧100局：仅任务级文字＋抓放双点

旧 `a2b-clean100` 的 `place_a2b_left` episode0 共153帧，执行右臂；整条示教只有 `With the right arm, position the pink car with purple windows left of the metallic phone with glass screen front.`。下面保留旧像素，左原图、右旧标记图。

![旧双点示教四帧：左原图，右旧标记图](../../../exports/visual-steering-1202/public/data-example-left.jpg)

| 帧 | 含义 | 右夹爪state→action | 旧标记 |
|---|---|---|---|
| 0 | 初始 | `1.000→1.000` | 下一抓取点＋其后释放点 |
| 58 | 抓取事件，继续闭合 | `0.472→0.397` | 保留同一对点 |
| 140 | 释放事件，继续张开 | `0.528→0.603` | 释放端点仍保留同一对点 |
| 152 | 释放后末帧 | `1.000→1.000` | 清除标记 |

前三帧为 `right / grasp=[377.6301,349.3515] / release=[441.1961,222.2063]`，属于640×480训练头图。点来自示教事件的 TCP 位姿和相机投影；第140与152帧的六个右臂关节目标相同，只改变夹爪开度。

第58帧的实际右臂数值如下；左臂均为 `[0,0,0,0,0,0,1]`：

```text
state ：[0.786202, 2.160113, 1.465017, −0.876318, 0.003534, −0.947196, 0.472362]
action：[0.786202, 2.160113, 1.465017, −0.876318, 0.003534, −0.947196, 0.396985]
```

观测／state取native帧t，action取t+1关节目标；loader再组成H50，沿用原mean/std，模型内部补到32维，执行仍为14维。旧 `raw/marked` 只差头图；新联合文本与路径见第2节。[历史完整JSON](../../../exports/visual-steering-1202/public/examples-a2b-episode0.json) · [数据实现](../../../exports/visual-steering-1202/data/README.md)。
