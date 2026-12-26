# GAR 174 百步模型 90k 里程碑

本轮共训练 100,000 步，按同一组 192 个初景、四种风格的闭环总成绩选择第 90,000 步。一次生成 100 步，反应式控制器可提前重看现场，每局最多 700 步。默认先用 `Style: fast.` 和 CFG 1。

| 权重 | 原速 | 快速 | 小心 | 高抬 | 总成功 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 84.5k | 187 | 186 | 186 | 186 | 745/768 |
| **90k** | **186** | **189** | **188** | **186** | **749/768** |
| 100k | 186 | 185 | 184 | 185 | 740/768 |

[成绩、风格与服从性分析](198_results179.md) · [分组统计](hub180_groups.json) · [全部下载地址与 SHA-256](hub180_manifest.json) · [对应源码和复现说明](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/gar174-h100-90k-complete-20261226)

## 按用途取文件

| 用途 | 入口 | 内容 |
| --- | --- | --- |
| 运行 90k | [ModelScope 模型目录](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar174-h100-90000) | 动作专家、训练配置、加载说明和成绩，合计 5 个文件 |
| 取训练数据 | [数据总索引](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/166/pool.json) · [轨迹清单](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/166/manifest159.json) | 沿用 59 卷、498 条完整轨迹、116,079 个训练起点 |
| 重看 90k | [快速](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar174-dec26/gar174-90000-fast-1.zip) · [原速](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar174-dec26/gar174-90000-normal-1.zip) · [小心](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar174-dec26/gar174-90000-careful-1.zip) · [高抬](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar174-dec26/gar174-90000-lift_high-1.zip) | 768 局，216,336 步动作，2,598 次策略调用 |
| 比较三份权重 | [完整评测目录](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar174-dec26) | 12 卷闭环共 2,304 局、649,393 步动作、7,804 次策略调用 |
| 检查引导 | [follow 和 CFG 合卷](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar174-dec26/gar174-follow-cfg.zip) | 每份权重 93 组近端、70 组远端，共 2,790 份模型输出。另有 84.5k 的 102 个 CFG 样例、612 份输出 |

### 如何加载

底座取同一模型仓库的 [model.safetensors](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/resolve/master/model.safetensors)，按 Sidney e49e2ab 的 RLinf 转换流程生成原生多任务权重目录。把 `size_policy.json` 里的 `base_model`、`trained_from`、`gar_parent` 都指向该目录，再用 GAR 加载 `actor/model_state_dict/full_weights.pt`。当前版本从多任务底座直接训练，推理专家含 210 个张量和引导掩码投影，载入时指定 100 步。该包只用于推理，不含优化器。

### 每局具体保存什么

打开对应压缩包的 `formal/A/seed-编号/`。先看 `result.json` 和 `review142.mp4`，再按问题找原始记录。

- **动作与状态逐步保存。** `input-*.npz` 中的 `actions` 保存本轮百步计划，`executed142.npz` 中的 `issued14` 保存实际下发的 14 维动作，同时保留引导值与掩码、双手位置、物品位置、抽屉位置、把手位置和夹爪开度。截断和重看查 `reaction.jsonl`、`chunks.jsonl`，部分重规划现场另有 `proposal-*.npy` 和 `candidate-*.npy`。
- **图像按决策时刻保存。** `input-*.npz` 有当时的三相机输入，`terminal142.npz` 保留结束画面。回顾视频按 10 步间隔及决策时刻叠加轨迹，12 组共 85,310 个视频帧、10,108 个真实画面时刻。每个真实时刻见 `review142.json` 的 `actual_rgb_steps`。逐控制步连续 RGB 需按轨迹重拍。
- **条件实验单列。** follow 合卷含目标、分支和模型输出数组，衡量条件响应，未计入闭环成功局数。新恢复示范另行归档，未混入本轮训练池和成绩。

**找一局具体例子。** 在[逐局表](hub180_cases.csv)按权重、风格、初景号筛选。90k 快速档的 0 号魔方实际执行 302 步，模型调用 4 次，真实画面共 5 个时刻，轨迹回顾视频共 40 帧。打开 `gar174-90000-fast-1.zip` 中的 `formal/A/seed-0/` 即可检查原始记录。[核对脚本](hub180_cases.py)同时确认了 2,304 局的每步动作和状态长度、每次模型输入及 100 × 14 提案形状。表中 `preview_errors` 单列预演报错次数。

## 归档与核验

2026 年 12 月 26 日完成[匿名下载核验](hub180_verified.json)。5 项模型文件与 15 项评测文件合计 7,293,199,779 字节，20 项逐文件 SHA-256 全部匹配。其中 100k 四卷、follow 合卷和两份评测索引另有[独立回读](hub180_readonly.py)，7 项与主回执一致。

[专家上传](hub180_model.py)保留训练来源和底座摘要。[评测打包](hub180_pack.py)检查相同 192 个初景、局数、动作长度、视频大小和调用数量。[评测上传](hub180_ship.py)逐卷回读核对。[索引汇总](hub180_index.py)按字节数和 SHA-256 匹配回执。已发布训练集复用原卷，本次匿名取回两份索引，按平台目录核对 59 份分卷和轨迹清单的大小与 SHA-256，并与训练实配对应。见[训练池核对记录](hub180_pool.json)。
