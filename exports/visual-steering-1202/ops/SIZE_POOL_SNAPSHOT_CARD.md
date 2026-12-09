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

早期收集的恢复轨迹保留完整原前缀与成功纠正。后续评测产生的恢复视图从实际教师介入开始计帧，打包完整纠正片段，并提供当时已存的介入前策略输入，频率与原记录相同。`prefix_frames` 是原始执行在介入前的动作数，`frame_zero` 说明第一条训练数据的位置。只将 `spans` 内动作作为正监督。

下载 `manifest.jsonl`、`read_size_pool_snapshot.py` 以及对应轨迹 ZIP。安装 PyArrow 和 Pillow 后即可离线读取。下面从第一条恢复中取第一个允许监督的动作。

```python
import json
from pathlib import Path
from read_size_pool_snapshot import read_frame

folder = Path(".")
r = next(row for row in map(json.loads, (folder/"manifest.jsonl").read_text().splitlines())
         if row["pool"] == "recovery")
frame = read_frame(folder, "recovery", r["scene"], r["spans"][0][0])
print(frame["record"]["action"], frame["label"], frame["images"].keys())
```

官方示教由 Tianxing Chen 等发布，基于 RoboTwin 2.0。标记与成功恢复处理来自本项目。原图池在本轮单独登记，官方原图与此前发布的完整专家、恢复样本可由下列来源获得。[RoboTwin 官方数据](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) · [本任务官方原图与分段](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Blocks-Ranking-Size-Subtasks) · [早期成功恢复](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Recoveries) · [处理代码](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202)
