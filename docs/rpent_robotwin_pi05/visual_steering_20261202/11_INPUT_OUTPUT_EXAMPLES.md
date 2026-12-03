# 实际推理与训练样例

2026-12-03。**当前统一：抓取圆点＋释放十字，左洋红、右青色，有黑边，不加线。** 数据、在线推理、恢复样本共用 `gr00t2-points-v1` 和同一绘图器。旧path版图只留历史记录，本页全部训练样例展示当前点式版本。

## 1. 现在能不能跟标记走

原多任务π0.5尚未做本项目SFT。同一个初景、同一句指令，只把十字从车左移到车右，**两次实际执行都把肥皂放到车左侧**；右侧视觉目标未被遵循。

![相同初景和文字，只改变释放十字；右列为两次实际最终观测](../../../exports/visual-steering-1202/public/marker-follow-pair.png)

```text
Using the left arm, pick up the blue soap and place it at the marked release cross.
```

| 项目 | 左十字请求 | 右十字请求 |
|---|---|---|
| 环境 | place_a2b_left / demo_clean / seed100000 | 完全相同初景 |
| 动作臂/抓点 | left / [174,126] | 相同 |
| 放点（320×240坐标） | [110,188] | [230,188] |
| 执行动作 | 147个QPOS14 | 147个QPOS14 |
| 实际结果 | 放到车左侧 | 仍放到车左侧 |

首个实际RPC文字、state、双腕图完全相同，标记头图相差880像素。环境原生判定两次都成功，因为原生目标是“放左”；视觉遵循看请求的十字与实际落点。[完整数值](../../../exports/visual-steering-1202/public/marker-follow-1203.json)

实际RPC：头图[1,240,320,3]、腕图[1,2,240,320,3]、state[1,14]；14维为左6关节＋左夹爪＋右6关节＋右夹爪。π0.5经原预处理接收3×224图，生成H50动作块；原语执行后提供新观测。当前agent提示已统一为原目标＋当前子指令，见下例的同式训练文本。

## 2. 一条训练数据展开：右臂搬粉色小车

这是真实新版 `sample-joint-points-v1` 的A2B episode0，共153帧。每行：**原头图 → 实际训练标记头图 → 当前子指令**。

![当前点式A2B训练样例：原图、标记图、实际子指令](../../../exports/visual-steering-1202/public/joint-points-place_a2b_left.png)

| 帧段 | 当前语言 | 视觉标记 |
|---|---|---|
| 0–58 | 右臂接近并抓住粉色紫窗小车 | 抓取圆点＋之后释放的十字 |
| 59–140 | 抬起小车，移到金属手机左侧并放下 | 保持同一对点；不是画一条搬运线 |
| 141–152 | 张开并保持右夹爪打开 | 释放已结束，去掉标记 |

第59帧实际训练字符串：

```text
Task goal: With the right arm, position the pink car with purple windows left of the metallic phone with glass screen front.
Current instruction: Use the right arm to lift the pink car, move it to the left of the metallic phone with the glass screen, and place it there.
```

0–140帧的抓/放位置为 `[377.6301,349.3515]` / `[441.1961,222.2063]`，属于640×480原图，实际臂right所以是青色。抓点代表原抓取位置；小车移动后它不会跟着小车跑。阶段文字变了，这一轮抓放的目标点仍保留。

标签由原专家程序、实际图像和实录夹爪事件确定：抓取58、释放140。取事件TCP经当前相机投影；EEF→TCP沿RoboTwin源码加局部[0.12,0,0]偏置。观测/state来自原生t，动作来自t+1；真实动作与原canonical逐值一致。

例如第59帧，右夹爪state约0.396985、下个action约0.321608，仍在夹紧过程；当前语言描述这整段搬运子任务。原始14维state/action、每帧训练字符串及统一点式JSON都可在[完整样例数据](../../../exports/visual-steering-1202/public/joint-points-samples.json)查看。

## 3. 多步骤样例：先红块，再绿块

这条stack_blocks_two episode0共311帧，两段均用左臂。0–141帧把红块放到底座位置；142–310帧把绿块放到红块上。切换对象时更换子指令及抓放点。

![当前点式堆叠样例：红块子任务和绿块子任务](../../../exports/visual-steering-1202/public/joint-points-stack_blocks_two.png)

第142帧当前指令是 `Use the left arm to place the green block on the red block.`，同时保留原整任务目标。两条样例合计464帧、5个语义段，原state/action保持，训练/在线调用同一renderer；原OpenPI loader已读入**三相机224²、state32、H50×32动作**，沿用Sidney原mean/std。[实际loader回执](../../../exports/visual-steering-1202/public/joint-points-loader.json)

## 4. 恢复采集与标注样例：受控掉落后重新抓放

**这条先用于检查接管、实际动作记录和抓放标注。后续恢复数据从真实推理失败中采集：先让当前agent＋VLA多次执行，找到实际出错位置，再重放到介入点、让Codex写修复程序。** 本条主动掉落保留为流程样例，不计入自然失败恢复批次。

实际链：重放100动作 → 主动开爪10动作使肥皂掉落 → Codex按真实掉落图和参考动作编写纠正程序 → 教师1193动作，原生成功。

![受控掉落、实际恢复结果与teacher训练输入](../../../exports/visual-steering-1202/public/recovery-example-1203.png)

```text
Task goal: Using the left arm, move the blue soap for hand washing left of the small green toycar.
Current instruction: Regrasp the fallen blue soap with the left arm, lift it, and place it to the left of the green toy car; then open the gripper.
```

训练导出是1193条teacher样本：动作前图/state＋实际action。该段抓取447、释放1190，最后两帧无标记；此次已把全部sidecar统一为同一schema，四个代表帧重新渲染与原保存像素完全相同，图像/动作数据未重写。这条是**受控扰动恢复**。[样本与实际程序](../../../exports/visual-steering-1202/public/recovery-example-1203.json) · [原loader回执](../../../exports/visual-steering-1202/public/recovery-loader.json) · [统一格式回执](../../../exports/visual-steering-1202/public/recovery-points-unified.json)

采集参考Agentic-Teacher的真实失败前缀与程序接管；本条受控扰动的依据另来自RACER。后续自然失败沿前者：保留原请求、实际图/state/action和失败位置，纠正成功后补同式阶段语言与抓放点，再进入同一joint。具体入口见[10](10_AGENT_TOOLS_AND_RECOVERY.md)。

## 5. 推理中的监视函数实际做了什么

Codex看初图，选点[173,126]/[113,185]，自己写并注册monitor；一次run_monitored_policy内部连续执行146动作/3个H50块。函数每块读取块内逐动作反馈，未触发就继续VLA；出现开爪转变才返回agent。该次原生成功。

```text
Codex：register_monitor(code)
    → run_monitored_policy(instruction, guidance)
        → VLA → monitor=False → VLA → monitor=False → VLA
        → monitor触发：gripper_open_transition
    → Codex看新图/状态，决定下一步或完成
```

这是agent写常驻函数后由函数召回的实际回合，执行区间52.814秒；max_chunks=8是本次显式预算，实际用了3块。[完整监视代码](../../../exports/visual-steering-1202/public/agent-written-monitor.py) · [真实工具输入输出](../../../exports/visual-steering-1202/public/agent-monitor-tools.json) · [Codex记录](../../../exports/visual-steering-1202/public/agent-monitor-transcript.json)

**后续先重复推理、归纳常见失败，再写对应函数。** 上例只验证“函数常驻→触发召回”已通；下一步把同一推理链的成功和失败片段放在一起看，明确失败出现前能观测到什么，再让Codex生成监视条件，用这些片段检查触发时机。普通区间持续运行VLA，触发才重新看图、改指令/点或接管。

目前已有的实际问题是上面“请求右侧十字、实际仍放左侧”。它提供一个视觉遵循失败候选；仅看夹爪开合无法判断放错位置，需要目标位置的观测/跟踪。抓空、掉落、停滞是否常见，要由后续多次实际执行确认。常驻代码机制参考[Code-as-Monitor](https://arxiv.org/html/2412.04455v2#S3.SS3)；按本项目实际失败选择函数，是本轮确定的实施顺序。

## 6. 模型224输入里标记是否清楚

下图左列旧尺寸，右列当前尺寸，经过实际OpenPI ResizeImages及PyTorch预处理。当前点式样例、上面的左右十字测试、恢复数据都用右列画法。

![实际224输入中的旧版和当前标记尺寸](../../../exports/visual-steering-1202/public/marker-224-openpi.png)

640×480：圆半径12、十字半长20、线宽7、黑边5；320×240：6/10/4/3。依据是[GR00T2 Figure8](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=12)的disc/plus、臂颜色与可见比例；这些像素数是本项目取值。

当前格式及训练/推理像素一致检查见[CPU回执](../../../exports/visual-steering-1202/public/points-style-tests-1203.json)。旧小点与path-v3样例保存在历史产物中，不作为当前训练输入说明。
