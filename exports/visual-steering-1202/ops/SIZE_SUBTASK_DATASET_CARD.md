---
license: mit
task_categories:
- robotics
---

# RoboTwin · 按尺寸排列积木的 150 个子任务段

本数据基于 [RoboTwin 项目](https://github.com/RoboTwin-Platform/RoboTwin) 与 [TianxingChen/RoboTwin2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) 的 `blocks_ranking_size` 官方 clean 50 条示教，由 yutenjiNyamu 整理子任务边界与标记。完整轨迹 23,170 帧，三个尺寸各 50 段。输入包含头部、左右腕相机、14 维状态、整任务或细指令，监督为 14 维实际动作。所有图像已包含在本仓库。

每条保留完整原图和标记两种 Parquet 视图。每个动作窗口按指定物体的 `[start, stop)` 范围截断。100 次中间换块由松爪后的稳定落位确认。第 31 条的最后一次落位被夹爪遮挡，使用官方成功终局结束。完整专家示教均感谢原作者。原数据及许可证、种子、源版本和 SHA-256 可由本包追溯。

- `raw/`、`marked/` 各包含 50 个可独立读取的完整 Parquet 文件、对应三相机和语言表。原图视图的语言为整任务指令，标记视图为逐阶段细指令。
- `segments.jsonl` 每行一段，记录轨迹、种子、物体、操作臂、帧边界和两种文件路径。`subtask-pools.json` 为可移植的分对象采样清单。
- `labels/` 包含标记、几何和逐轨迹标注。`boundary-audit.json` 保存松爪帧与视觉确认帧，`provenance.json` 保存来源与语言分布。`SHA256SUMS` 可用于离线校验。
- 帧号从 0 开始，末尾完成后的收手保留在整条轨迹。专家示教均先小后中再大，RoboTwin 的终局允许其他合法顺序。

下载后可离线读取。例如安装 numpy、Pillow、pyarrow 后运行：

```sh
python read_size_subtask.py --episode 43 --object small --view marked
```

[数据处理与切换实现](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/visual-steering-sft-20261202/docs/rpent_robotwin_pi05/visual_steering_20261202/68_SIZE_SUBTASK_SWITCH.md) · [完整 50 任务专家标注](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Steering)
