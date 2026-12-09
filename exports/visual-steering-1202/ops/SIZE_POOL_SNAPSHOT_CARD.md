---
license: mit
tags:
- robotics
- RoboTwin
- imitation-learning
---

# RoboTwin 排列积木标记与成功恢复数据，261209

本快照保存 blocks_ranking_size 任务已经可以读取的两种训练视图。标记池有 MARKED_COUNT 条，包含官方 clean 示教与已采集且实际成功的策略轨迹。成功恢复池有 RECOVERY_COUNT 条。此次发布没有追加仿真、失败恢复或重新打标。

每条轨迹可单独下载。ZIP 内的 Parquet 自带头相机与左右腕相机图像、14 维状态和动作。`labels.jsonl` 是原有逐帧细指令与标记，`record.json` 的 `spans` 是原训练池允许采样的半开区间。`manifest.jsonl` 索引池、场景、种子、帧数和区间。整条帧数与允许监督的动作数分别见 `summary.json`。

恢复池每条一个 ZIP。用绝对步号可从原策略的第一步读到教师成功的最后一步，所需前缀都在这条恢复自己的 ZIP。19 条共有 16,949 个实际执行动作。早期 2 条从起步就有逐动作三相机。后期 17 条已补入原策略的 9,025 步状态和动作，含 184 组三相机策略输入和 73 次额外记录的头相机及深度观测。教师接手后的图像仍为逐动作记录。17 条原前缀中有 8,841 步缺三相机，读取器如实返回可用视图。每条的原前缀动作 SHA‑256 与成功教师接手时的重放回执一致。

`iter_recovery_steps` 顺序读整条。`read_recovery_step` 按整局绝对步号读一步。`step=t` 给出执行第 t 个动作前的状态和这一步实际执行的动作，`phase` 区分原策略和教师，`has_three_views` 表示该步有三相机，`eligible` 沿用原审核的正监督区间。后期 17 条的前缀可作上下文，保留已发指令、抓放点和真实策略输入，原有监督资格不变。较早的 `read_frame` 仍按原训练视图局部编号读。`record.json` 记录两套编号的关系及接手边界。

下载 `manifest.jsonl`、`read_size_pool_snapshot.py` 以及选中的恢复 ZIP，保留 `recovery/` 路径。安装 NumPy、PyArrow 和 Pillow 后可离线读取。例如 384065 的 0–418 步是原策略，419 步起由教师接手。

```python
import json
from pathlib import Path
from read_size_pool_snapshot import iter_recovery_steps

folder = Path(".")
r = next(row for row in map(json.loads, (folder/"manifest.jsonl").read_text().splitlines())
         if row["pool"] == "recovery" and row["seed"] == 384065)
for frame in iter_recovery_steps(folder, r["scene"], start=418, stop=421):
    print(frame["step"], frame["phase"], frame["has_three_views"], frame["eligible"])
```

官方示教由 Tianxing Chen 等发布，基于 RoboTwin 2.0。标记与成功恢复处理来自本项目。原图池在本轮单独登记，官方原图与此前发布的完整专家、恢复样本可由下列来源获得。[RoboTwin 官方数据](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) · [本任务官方原图与分段](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Blocks-Ranking-Size-Subtasks) · [早期成功恢复](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Recoveries) · [处理代码](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202)
