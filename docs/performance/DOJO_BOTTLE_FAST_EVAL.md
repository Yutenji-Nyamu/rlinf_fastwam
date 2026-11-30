# Dojo 丢瓶子的独立评估与 Fabric 实测

**11 月 30 日更正。** 第 10 轮权重当晚已留存，旧启动器漏接了两种渲染的配对评估。第 20、30 轮正式独评仍是每卡一个 32 槽进程，各计分 16 局。修正实际入口后，第 10 轮权重在同一批布局上的逐步、按块渲染分别为 13/32、15/32。第 40 轮正式独评已实跑每卡两个 8 局进程，逐步渲染，19/32，耗时 14.1 分钟，完整检查点已保存。[本次实测](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/docs/performance/DOJO_BOTTLE_ROUND_TIMING.md)

独评设置：**每卡 2×8，逐动作渲染**。正式训练每卡 4 个仿真进程、每进程 8 局。独评每卡只需 16 局，快版用 2 个进程、每进程 8 局。策略每 50 个动作看一次三相机图，仿真逐动作控制和判分，最多 700 个动作。独评每组 1 局，使用固定评估布局、原生成功条件。[训练设置和此前实测](DOJO_BOTTLE_SPEED.md)

## 同一模型的独评

同一冻结 π0.5 在 32 个布局上分别运行两次，每个布局使用相同指令和逐次高斯噪声序列。两种模式都用两个 8 局进程。完整回合比较的是两套预定设置，快版少画中间帧，也缓存瓶、桶的固定形状。该缓存此前经过 1,544 次同姿态判定对照。下节的固定动作实验把两边形状缓存设为相同，单独比较渲染。第二批交换两卡的设置。计时包含启动仿真与独立测试用冻结模型，正式训练有常驻模型。

| 评估布局 | 逐步渲染 | 查询时渲染 |
|---|---|---|
| 前 16 个 | 13.8 分钟 · 12/16 | 6.4 分钟 · 6/16 |
| 后 16 个 | 13.9 分钟 · 6/16 | 6.1 分钟 · 7/16 |
| 32 局合计 | 18/32，平均 3.53 瓶 | 13/32，平均 3.19 瓶 |

两批的平均启动至结束时间缩短 55%，只计重置后模型与环境交互缩短 65%。逐布局看，4 局由败转胜，9 局由胜转败。正式训练此前的独评采用每卡一个 32 槽进程，每卡计分 16 局，曾实测 30.5 分钟。两种评估设置在曲线中按版本标记，各自用同设置的原模型衡量训练提升。[逐局结果和分项时间](../../experiments/dojo-bottle-stage-grpo/process-scaling/eval-paired.json) · [RoboScope 同类评估方案](https://github.com/MINT-SJTU/RoboScope-Kit)

**采用每卡两个 8 局进程，每个动作步渲染。** 逐步版两批都约 14 分钟；旧单进程线上约 30.5 分钟，两项计时场景不同。按块渲染适合采样和快速筛选。它会改变模型实际看到的图，且本批冻结模型少成功 5 局，足以影响对几个百分点学习收益的判断。逐步版也记录自己的冻结基线 18/32。此次尚未在同一个训练后检查点做两种渲染的成对复评，所以两种分数分别归档。

## 相机、动作和物体是否改变

四个布局各重放同一段 200 步动作，在开局及第 50、100、150、200 步保存头部、左腕、右腕的原始 RGB、机器人关节和瓶子位姿。然后固定关节输入、指令、策略权重与噪声，只替换相机图，比较模型预测的 50 个动作。表中取四个布局、四次中途查询的中位数。最后两行单独用第 200 步的四个布局。

| 配对条件 | 原图平均绝对像素差，头 / 左腕 / 右腕（0–255） | 换图后 12 个关节整块均方根差 |
|---|---|---|
| 逐步渲染重复运行两次 | 0.45 / 0.48 / 0.40 | 0.20° |
| 逐步渲染与按块渲染 | 4.55 / 6.82 / 3.71 | 1.46° |
| 按块渲染下关闭与开启 Fabric | 0.85 / 0.92 / 1.27 | 0.38° |
| 逐步渲染，第 200 步原地多取三次画面 | 0.74 / 1.63 / 1.30 | 0.59° |
| 按块渲染，第 200 步原地多取三次画面 | 1.70 / 3.49 / 2.64 | 1.67° |

按布局分别取中位数，4 个独立布局中有 3 个在切换渲染节奏时的动作变化大于同设置重跑。一个布局的多次查询属于同一段轨迹。

只换头部图是 0.99°，只换腕部图是 1.06°，只换关节输入是 0.00°。同输入同噪声重复推理的最大差为 0.000°，同一画面换一份高斯噪声的中位差为 5.00°。重复取图前后四个瓶子的位置最大差 0.000 毫米，关节状态最大差 0.000000。每次首次入桶的动作步、奖励与终止标记是否逐步对应，以及每种条件的夹爪差异都在数据表中。独立仿真重放中物体接触仍可能产生轨迹分歧，因此另设了同设置重复和静止重复取图两组对照。[ManiSkill 的动作回放与状态回放](https://maniskill.readthedocs.io/en/latest/user_guide/datasets/replay.html)

[本次三相机、像素差和动作曲线](../../experiments/dojo-bottle-stage-grpo/process-scaling/eval-view/camera-action.png) · [全部布局与时刻的网页，下载后打开](../../experiments/dojo-bottle-stage-grpo/process-scaling/eval-view/index.html) · [逐例数值](../../experiments/dojo-bottle-stage-grpo/process-scaling/direct-effects.json)

### 此前的加速查到了哪一层

| 加速改动 | 当时直接比较的内容 |
|---|---|
| 丢瓶子从 1×32 改为 2×16 个仿真环境 | 相同动作的 12,200 个实际执行步，逐局阶段、成败、结束步一致。开局头图与腕图平均差 3.6 / 4.4 灰度级；同噪声首个动作块 12 关节均方根差约 1.0°，交换 GPU 后约 1.1°。同图换噪声约 5.5°。进入闭环后，32 局中 11 局由败转胜、6 局由胜转败。|
| 丢瓶子每卡 2、4、5 个进程 | 回放 6,400 步，核对了阶段奖励和结束标记。两进程与四进程闭环各完成 16/32、15/32，平均均为 3.28 瓶，个别布局结果不同。|
| 倒液体按块渲染 | 三个布局重放相同动作，开局关节对齐，机器人还未运动时腕部画面已有约 11–13 灰度级的均方根差。另完成两版各一轮 128 局真实更新。|
| 丢瓶子复用几何投影 | 在同一仿真状态同时调用新旧判定，1,832 个样本含 629 个阳性，判定逐例一致。|
| 丢瓶子缓存瓶、桶自身的形状 | 另做了 1,544 次同姿态对照，40 次为入桶，新旧结果逐次一致。单项判定用时从 1.758 秒降至 1.231 秒。|
| DSRL 的 SAC 更新 | 同一回放连续更新 105 次，在相同观测和噪声下比较小策略输出。入选组合在 RT2 / Dojo 的均方根差分别为 0.000686 / 0.000230，使用模型原生输出单位。另一个 CNN 内存布局候选没通过输出检查，已撤下。|
| EXPO 回放缓存 | 用真实的 A、B、A 三次读取，与无缓存版本核对训练窗口的内容。第三次读取 132 → 0.185 毫秒，内容一致。|
| 早期 RT2 clean RLT 仿真分进程 | 相邻训练段记录到采样 18.8 → 10.0 分钟，主要证据是吞吐、并发数和显存。这组材料里未找到逐图、同噪声的动作对照。|

[以前的原图和动作](../../experiments/dojo-bottle-stage-grpo/process-scaling/eval-view/history.png) · [分进程原报告](DOJO_SPEED_TRIAL.md) · [进程数实测](DOJO_PROCESS_SCALING.md) · [倒液体渲染对照](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4762c5dd53825250003202d7b572e813acc5b874/experiments/dojo-pour-render-ab/measured.md)

[DSRL 的数值和数据流验收](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4fbe8b6fe697fed5b5d48030eef043de98041a3c/docs/dojo_rl/24_DSRL_FP32_ACCEL_20261105.md) · [EXPO 读取测试](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/3685f54dfb8c5e2191dce02583c4cedac60a3237/docs/methods/expo-ft/REPLAY_CACHE_REVIEW_20261008.md) · [RT2 clean RLT 计时](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/dbf2e488f41ba9ffe1489b653d1f7a0f0e1ecd83/experiments/rt2-fastwam-switch-192/microbatch-resume/rlt-exploration.json)

## 普通训练轮还可以省什么

普通轮原有 16.2 分钟。物理步进约 5.7 分钟，准备两批场景约 5.2 分钟，控制和投瓶判断约 2.3 分钟。下表使用同一动作回放的 8 局，每条 200 步，共 4 个不同布局；第二次交换两卡。

| 项目 | 实测 | 取舍 |
|---|---|---|
| Fabric | 两次普通物理步进为 41.4 / 42.5 秒，开启后 7.3 / 7.2 秒。含控制、取图与判分的 200 步为 62.2 / 64.5 秒，对应 30.1 / 29.1 秒 | Fabric 让渲染器直接取得仿真位姿。两次都从现场确认 Fabric 和 USD 回写开关。四个布局的画面、瓶子位置和模型动作见上表；下文另有 32 局完整执行。|
| 开局相机预热 | 每次 40 份完整观测，合计 0.29–0.33 秒；同期等待相机出帧 14.6–14.7 秒 | 保留官方流程。只省返回值拼装，一次重置收益很小。|
| 同步重复的投瓶判定 | 第一组对照的 6,126 次判定中，1,470 次与同一动作步先前的查询完全相同，重复计算用 1.29 秒 | 同一步可复用同一组参数的判断结果，下一步重算。正式训练继续使用现有判定。|

官方开局先让物体静置并检查稳定，再推进 200 个仿真小步，每 5 步等待相机并组装一次观测。这些图在开局函数里被丢弃；进入任务后供策略使用的三路图由观测接口另取。[Dojo 开局](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/src/eval_client/eval_env.py) · [相机观测](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/observation_manager/obs_manager.py)

**Fabric 完整回合。**同一个冻结模型、同一张卡、同一批布局和逐次噪声，只切换 Fabric 开关。每 16 局平均从 6.3 分钟到 4.2 分钟。32 局成功数从 13 到 9，平均投瓶数从 3.19 到 3.12，3 局由败转胜，7 局由胜转败。固定动作对照包含每 50 步的阶段记录；完整回合的逐布局成败和可配对的中途查询记录在数据表中。这批结果描述冻结策略执行，训练后的泛化表现由独立评估衡量。

**同一段动作下的瓶子位置。**第 200 步，不开 Fabric 的两次回放位置最大差 0.00 厘米，开启的两次为 0.00 厘米。只切换 Fabric 后，两张卡都复现同一个瓶子偏移 15.5 厘米（布局 0，bottle1）。32 个瓶子读数里有 3 个相差超过 1 厘米，平均差为 0.72 厘米。本次最大差记录自 Dojo 用于投瓶判定的位置接口。它包含了更换同步路径后，任务程序实际读到的位姿变化。另在 Fabric 开启的两个布局，直接读取 PhysX 刚体位置，核对 40 个瓶子位移。最大实际移动 909.8 毫米，任务接口与 PhysX 的位移最大差 0.0 毫米。 当前正式训练继续用原同步路径，Fabric 更适合作为单独版本比较。

在保存了逐次输入和动作的后 16 个布局，开局两边的预测关节均方根差中位数为 0.21°。两边各自执行自己的动作后，到第 500 步仍能配对的 14 局达到 39.07°。这是场景、画面和决策反复相互影响的累计差异。

Fabric 的同步路径参见 [Isaac Lab](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/api/lab/isaaclab.sim.html#isaaclab.sim.SimulationCfg.use_fabric) 和 [OmniGibson](https://behavior.stanford.edu/omnigibson/under_the_hood.html#sources-of-truth-usd-physx-and-fabric)。[Dojo 投瓶规则](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/task/RoboDojo/tasks/put_bottles_into_dustbin.py) 与 [ManiSkill 的同步判定复用](https://maniskill.readthedocs.io/en/latest/_modules/mani_skill/envs/tasks/tabletop/stack_cube.html)给出判分参考。

独评入口为 [native_entry.py](../../tools/dojo_grpo/native_entry.py) 和 [native_shards.py](../../tools/dojo_grpo/native_shards.py)。快版配置为 `eval_renderer=chunk`、`eval_sim_processes=2`、`eval_envs_per_card=16`。移除这三个独评覆盖项后，下次独评即恢复逐步渲染和单进程。训练参数独立设置。[冻结策略配对脚本](../../experiments/dojo-bottle-stage-grpo/process-scaling/policy_eval.py) · [物理回放与开局计时](../../experiments/dojo-bottle-stage-grpo/process-scaling/worker_probe.py) · [双进程评估与训练切回测试](../../experiments/dojo-bottle-stage-grpo/process-scaling/test_eval_rpc.py)

本次第二批快版首次测试在读取查询时触发测试脚本的连接参数错误，这次未计分。正式训练随后记录一项仿真进程重置超时，退出的父进程留下八个本任务的仿真子进程，堵住了续训。清除残留后从完整第 7 轮恢复。已加了一项子进程退出测试：独立仿真进程在自己的调度进程被终止后自动退出，释放它持有的设备。包含额外对照或恢复的训练轮不计入常规训练速度。

恢复后已核对第 8 轮的新更新，2026-11-29 23:59:53 +0800 写完两份可续训分片。

## 已排队的训练后复评

第 10 轮完成后预留同一份策略权重。两种渲染各跑同样的 32 个评估布局，每卡两个进程各带 8 局。两边都使用原生物理、同一套投瓶判定、相同指令和逐布局噪声。前 16 局与后 16 局交换两卡的渲染设置。在五个查询时刻留存三路画面和预测动作，逐局记录投瓶数和成败。对照完成后接回原正式训练，并记录下一份成功写成的检查点。

这组对照用于判断渲染设置是否改变训练前后提升的判断。逐步渲染和按块渲染分别与同渲染的原模型成绩比较。原模型的完整回合对照中，按块版还使用了经同姿态对照的固定形状缓存；训练后这次两边统一用原生几何判定。[双卡交叉对照代码](../../experiments/dojo-bottle-stage-grpo/process-scaling/trained_pair.py) · [队列参数](../../experiments/dojo-bottle-stage-grpo/process-scaling/trained-pair-plan.json)

[5、6 卡每轮耗时与训练后相机对照](DOJO_BOTTLE_ROUND_TIMING.md)。
