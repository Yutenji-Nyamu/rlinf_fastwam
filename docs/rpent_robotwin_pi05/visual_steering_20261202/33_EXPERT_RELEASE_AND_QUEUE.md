# 专家数据第一版与后续顺序

12 月 7 日更新。5、6 卡的最新顺序为尺寸排序监视、评测和训练，最后从 CP10 继续瓶子 GRPO。[当前执行队列](55_SIZE_EVALUATION_QUEUE.md)

**v0.1.1 为全部 2,500 条专家轨迹发布了我们的标注与动作。** RoboTwin 50 个任务各 50 条，549,787 帧均可读取细指令、圆点和十字的位置、真实 14 维状态与动作。[下载专家标注 v0.1.1](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/robotwin50-expert-visual-v0.1.1)

| 下载或存储的内容 | 大小 |
|---|---:|
| 主 ZIP，含所有派生标注、状态、动作、帧索引和绘图代码 | 18.09 MiB |
| 另附的一条完整三相机轨迹，面包放入煎锅 | 44.25 MiB |
| GitHub Release 全部七个附件合计 | 62.84 MiB |
| 对应的 50 个官方压缩包，含全部三相机原图 | 23.78 GB（22.15 GiB） |
| 服务器已转换的完整三视图训练源文件 | 134.6 GiB |

原图已有固定公开版本。按任务取源，能让只看一个任务的人少下载，也能通过 SHA-256 和逐帧索引重建同一输入。服务器的 134.6 GiB 是另一种存储格式。需要一次缓存全部相机数据时，可在解压后的主 ZIP 目录执行以下 Python 代码。[全部官方原始包](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/9dc9299c163db059931898a9f0852098a61155a1/dataset)

```python
import json
from pathlib import Path
from read_expert_release import fetch_native

root = Path(".")
for task in json.loads((root / "manifest.json").read_text())["tasks"]:
    fetch_native(root, task["task"], root / "rgb-cache")
```

首版 v0.1.0 有 7 条待决。两条鼠标垫用已知尺寸、相机标定和可见角求出垫面中心，原图横坐标分别为 318.6 和 310.0（宽 320）。最后五条摇瓶用多视角或多时刻测定瓶盖相对夹爪的位置，核对每条六个摆动端点。可见端点用图上的瓶盖位置，出画端点给出屏幕边缘方向。两次发布分别冻结，可以复现修改前后的数据。[首版](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/robotwin50-expert-visual-v0.1.0) · [七条实图](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/download/robotwin50-expert-visual-v0.1.1/calibrated-targets.jpg) · [几何复核代码](../../../exports/visual-steering-1202/data/expert_anchor_review.py)

下载主 ZIP 和面包入锅示例 Parquet 即可查看一整条轨迹。只下载主 ZIP 也能读全部动作、指令和点。读其他任务的三相机图像时，读取器会按任务下载固定版本的官方相机包、校验 SHA-256 并缓存。源点用圆、目的点用十字，仅标记头图。三个相机和画点头图已用发布读取器与训练侧输入逐像素对读，每任务实测一帧。[读取示例](../../../exports/visual-steering-1202/data/EXPERT_RELEASE.md) · [原数据](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)

| 数据 | 怎样处理 | 这一项怎样算完成 |
|---|---|---|
| 官方示教 | 用真实动作、相机和阶段语义补细指令与目标点，问题例另取实际几何证据 | v0.1.1 的 2,500 条均有复核结果和完整的逐帧映射 |
| 自然成功 | 留实际三视图、状态与执行动作，按专家数据的同一语义重新标 | 每条有完整阶段、实际动作臂、可重画的点和当前指令 |
| 自然失败 | 留失败前缀、事件、种子，进入按真实失败恢复的队列 | 每个预定回合有最终结果，每次恢复有介入点、执行回执和原生成功判定 |
| 恢复成功 | 对照失败现场，保留重放前缀与实际成功修复过程 | 轨迹通过同一标注与读取链，保留原失败 ID，合并时只计一次 |
| 仿真或服务故障 | 单列故障原因和重试结果 | 采集统计可追溯，策略指标和成功训练样本均排除该项 |

**12 月 7 日，5、6 卡先跑 GRPO。** 暂停造数时，旧调度器仍在等 3,200 个场景的采集和恢复全部结束。12:43 已将双卡单独交给瓶子入桶 GRPO。训练从原始 Dojo π0.5 权重开始，成功得 1、失败得 0，同一条轨迹使用同一个优势值。每轮 256 条（128 个训练环境采两批），每组 8 条，学习率 5e−6，FP32 主参数和 Adam，目标 300 轮。旧阶段奖励 CP47 单独归档。新检查点位于 `/data2/chenyiteng/results/bottle-terminal-fp32-56/bottles-stage-grpo/checkpoints`。

造数和服务器 Codex 保持暂停。之后的视觉 SFT 从原 Sidney 多任务 π0.5 开始，两卡全局 batch 32，只训一次。

固定 32 局的训练前起点是 20/32（62.5%）。首轮 256 条训练采样中成功 56 条，更新梯度范数为 5.70。13:19 保存 CP1，两个训练分片均已写入 Data2。下一次固定评价按配置在第 10 轮进行。[首轮更新与存盘回执](../../../exports/visual-steering-1202/public/terminal-grpo-first-update-1207.json)

数据侧在采集后沿用专家标注经验，批量处理新增成功和恢复成功，按任务抽不同轨迹看图，修正同类错误后重建。专家和新增合为一份后，检查数据、发联合版 Release，再做正式视觉 SFT 和 50 任务前后评估。专家首版与这次联合发布分别编号。

标注、恢复和 GPU 采集代码位于现有大仓的视觉 SFT 分支。旧栈和升级栈的 RPent 改动各自保存在原大仓的分支里。专题索引链接两种入口。登录材料和服务器进程原始排查记录仅留运行端。[总索引](00_INDEX.md) · [标注循环](31_PIPELINE_REVIEW_LOOP.md) · [在线执行](30_INFERENCE_POINT_CONTRACT.md)

按 Git 内容逐文件对读了发布标签所对应的 593 份专题文件、7 份 RLinf 原生改动，以及旧、新 RPent 的 21 和 18 份原生文件。补入数据源清点脚本、常驻监视示例和相机采集辅助代码。可直接核对数据包校验、来源提交及文件数。[发布回执](../../../exports/visual-steering-1202/public/expert-release-v011-published.json) · [仓库核对结果](../../../exports/visual-steering-1202/public/instruction-source-audit-1205.json)
