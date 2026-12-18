# GAR · 抽屉需要看多远，一步蒸馏能省什么

[GAR 索引](README.md) · [示教事件](05_data.md) · [动作专家](18_sft.md)

**主干沿用一次预测 50 个动作、最多执行 50 个动作、每块去噪 10 次。第三阶段先看开柜后的 100 步规划。** 一步蒸馏独立验证。评测使用固定函数，计算一次计划无须调用在线 agent。

## 1. 为什么值得在开柜时重新规划

50 条官方抽屉示教共 13,460 个动作，平均 269.2 个，中位 269 个，最短 260 个，最长 284 个。假设从头分块，执行到尾，最后一块只执行剩余动作，结果如下。

|每次计划并执行的动作数|每条示教所需块数|50 条中可截出的完整滑动窗口数|
|---:|---:|---:|
|50|6|11,010|
|75|4|9,760|
|100|3|8,510|
|150|2|6,010|

示教 0 第 180 步拉开抽屉，第 190 步抬起物品，第 259 步松手。若在第 180 步重新规划，50 步只看到 230，100 步能看到 280，包含松爪。若从开局每 100 步机械地分块，第 200 步正好把搬运和松爪截开。

|两件事|间隔最短 / 中位 / 最长|从第一件事发生后向前规划 50 步能覆盖第二件事|规划 100 步能覆盖|
|---|---:|---:|---:|
|右手夹把手到拉开|49 / 51 / 53|18/50|50/50|
|拉开到左手松爪|68 / 77 / 83|0/50|50/50|
|左手抬起到松爪|59 / 67 / 73|0/50|50/50|

**同为 100 步，从开局固定切块，开柜与松爪在同一块的只有 0/50。改在开柜时出计划，覆盖 50/50。** 这是时间范围的统计。在线函数只需要识别当下已经开柜，未来何时松爪交给策略。覆盖率与实际成功率分开计算。

复算依据为[逐条长度与事件](window_stats.json)及[提取代码](audit_windows.py)。`n` 是动作总数，`events[2]` 和 `events[4]` 是开柜、松爪的动作序号，从 1 开始计。卡在块尾的事件仍属于该块。每条完整窗口数为 `max(0, n - H + 1)`，允许末尾掩码时另算。正式策略可能提前成功、打断或重试，实际调用次数从推理日志读取。

```python
import json
from pathlib import Path

rows = json.loads(Path("window_stats.json").read_text(encoding="utf-8"))["episodes"]
for h in (50, 75, 100, 150):
    pairs = [(r["events"][2], r["events"][4]) for r in rows]
    print(h, sum(max(0, r["n"] - h + 1) for r in rows),
          sum(b - a <= h for a, b in pairs),
          sum((a - 1) // h == (b - 1) // h for a, b in pairs))
```

## 2. π0.5 能否加长

模型一次预测的长度记为 H，实际连续执行上限记为 C，每次生成内部去噪次数记为 N。H 决定能否共同规划搬运和释放，C 决定隔多久看一次新画面，N 决定一块要调用几次动作网络。可先排整段双臂目标，在每次观察时截取未来 H 步。引导点数与三个量独立。

原模型[按配置创建动作噪声和掩码](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/pi0_pytorch.py)，[推理先缓存图文，再重复动作网络](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/8ae2d21d1d58240b7edd9c80783e76083f60b20b/rlinf/models/embodiment/openpi/openpi_action_model.py#L994-L1098)。长度可配，现有任务实现仍有几处写死了 50。

- 训练需要同步修改[窗口取数和有效长度](../../../../exports/visual-steering-1202/training/size_pools.py#L179-L240)。若只把模型改到 100，旧的有效长度上限仍是 50，使用阶段裁剪时后半段可能收不到监督。尾段保留有效动作，排除补齐位置。
- 推理同步修改[加载配置](../../../../exports/visual-steering-1202/inference/pi05_deployed_base.py#L114-L120)、[批量返回形状](../../../../exports/visual-steering-1202/inference/batched_pi05.py#L125-L137)和[逐局入口](../../../../exports/visual-steering-1202/inference/size_eval_episode.py#L330-L350)。执行器按 C 截取，阶段改变仍允许提前重看。
- 两档采用同一批场景、相同难度的引导和相同重规划时机。先在开柜时比较 H50/C50 与 H100/C50，观察能否提前规划好放置。再比较 H100/C50 与 H100/C100，测少看一次画面的代价。长块不会自动省调用，同样每 50 步重看时要计算更多动作。

## 3. 一次去噪能否生成整块

能。项目在 RoboTwin 调瓶子做过两套独立的 π0.5 对照。**一步生成仍然输出 50 个动作。** 下表是各自固定的 128 个开发场景。两套模型的动作变换、任务步数上限不同，按行组内比较。

|起点|方法|成功局数 / 128|
|---|---|---:|
|Sidney 多任务，绝对关节指令|原始 N10 / 原始 N1|74 / 64|
|同上|一致性蒸馏加专家动作监督，N1，训练 1,900 / 3,800 / 5,700 步|122 / 126 / 117|
|RLinf 调瓶子单任务，关节增量|原始 N5 / 原始 N1|111 / 98|
|同上|直接拟合老师最终动作，N1，峰值 / 末评|108 / 105|
|同上|一致性蒸馏 v2，N1，峰值 / 末评|119 / 113|

第一组同时做了单任务适配和蒸馏。第二组原始 N5 与 N1 的 128 局总时长分别为 20.47 和 20.48 分钟。减少网络调用能省下多少首动作等待，要单独量从收到图像到返回动作的延迟。建场、观察、物理执行、判分都仍需时间。

[Sidney 逐局结果](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/6eb82b567869fc050622c1e28d7e180f0385e0e4/docs/experiments/pi05_distillation/20261022) · [RLinf 原始评测和计时](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/6eb82b567869fc050622c1e28d7e180f0385e0e4/docs/small_flow_distillation/08_SINGLE_TEACHER_EVALUATION_20261027.md) · [全部检查点](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/6eb82b567869fc050622c1e28d7e180f0385e0e4/docs/experiments/server-review-20261102/points.json) 中取 `Native single task` 下的 `Direct` 和 `CP v2`。

**第三阶段优先复用一致性蒸馏 v2。** 老师沿去噪轨迹走一小步，学生从不同去噪进度出发，学习给出一致的最终动作，同时学习真实示教。保留原 32 维内部计算，旧 v2 只在真实 14 维计算两项损失。迁移到 GAR 时，老师和学生接收同一观察、动作引导和已知标记，已知目标保持不变，拟合尚需补全的有效动作。最简单的对照是同噪声下一步拟合多步老师的最终动作。

先从已学会抽屉的 GAR 教师比较 N10、N5 和 N1，再测蒸馏的 N1。各组分别统计无引导、稀疏、详细引导下的成功率、首动作延迟、总耗时和已知目标达成率。只有在密度提高时少步生成损失更小，才有依据支持“给足引导后生成更容易”。

[Consistency Policy 原文](https://arxiv.org/abs/2405.07503) · [旧项目计算路径](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/6eb82b567869fc050622c1e28d7e180f0385e0e4/docs/small_flow_distillation/18_CP_DROPOUT_WALKTHROUGH_20261028.md) · [v2 的 14 维计分](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/6eb82b567869fc050622c1e28d7e180f0385e0e4/docs/small_flow_distillation/21_PHYSICAL_V2_IMPLEMENTATION_20261028.md)
