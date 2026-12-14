# 抽屉与尺寸排序 · 实验归档

2026-12-14 快照，以本次盘点的完整存档为界。运行中的抽屉重抓取到 33,500 步，同一训练后续新增的步骤另计。正式结果按原评测口径分组。

[已校验的公开文件和待核批次](archive-261214/receipts/status.json) · [各批次逐文件 SHA-256](archive-261214/receipts) · [旧数据集校验表](archive-261214/existing-datasets.csv)

## 找一条实验

1. 在[成绩表](archive-261214/evaluations.csv)中按任务、步数或组合名选择一行。`weights` 给出模型路径。详见[实际提示表及 SHA-256](archive-261214/evaluated-weights.json)。
2. 进入[模型仓库](https://www.modelscope.cn/models/yutenjiNyamu/RoboTwin-pi05-Checkpoints-261214)，按 `evaluated` 找评测组合，按 `checkpoints.json` 找特定步的双卡断点。多槽组合需要加载同一目录下的 size_slots.json 和配套调度函数。
3. 打开[实验数据仓库](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-pi05-Evaluations-261214)。`experiments/catalogue` 存逐局结果。完整分片按 `traces/<split>/<run>/seeds.json` 的 part 定位。只有确实录下逐动作三相机图的回合才含 observations.zip，其余保留策略实际输入、动作块和仿真记录。
4. 例子见[抽屉 877 和 929](140_DRAWER_REGRASP_CASES.md)。`cabinet-regrasp-early-cabinet-train-origin192-v1-A` 对应 50k 常驻提示和 27k 重抓提示，182/192。对照[另外六种设置](139_DRAWER_REGRASP_50K.md)。

## 评测

|组别|批数|局数|逐局记录|
|---|---:|---:|---|
|抽屉固定 192 局|7|1,344|[drawer](archive-261214/drawer-results.csv)|
|排序固定 192 局|19|3,648|[sorting](archive-261214/sorting-results.csv)|
|排序不同版本的 96 局|11|1,056|[legacy](archive-261214/legacy-results.csv)|
|早期 8 局开发集|4|32|[dev](archive-261214/dev-results.csv)|

正式 37 组共 6,048 局。开发集、已替换的选种版本及中断前的尝试单列，不混入正式分数。用于配对比较时保留场景、指令、初始噪声及真实动态批量。

## 训练和速度

- [15 个作业](archive-261214/training.csv)含正式、续训、暂停和短测，覆盖 405,400 条实记更新。序号从 1 开始。抽屉与排序每 100 步的均值分别见[抽屉](archive-261214/drawer-loss.csv)和[排序](archive-261214/sorting-loss.csv)。动作专家 50k 记录到 49,998 个 loss，缺点不插值。16 行提示训练至 20,300 步的存档，正式评测用到 20,000 步。
- 数据仓 `experiments/training.zip` 保存配方、训练窗口和原始标量，`experiments/performance.zip` 对应 [260 份性能与数值校验记录](archive-261214/timing-files.json)。`reports/reports-261214.zip` 中 39 份网页、诊断和图表一起解压，保留相对路径。
- 可恢复软提示存档共 1,692 份，另有 9 份仅推理提示。完整模型推理权重按 36 个动作专家步点和 4 个全参数试验步点归档，46k 直接复用[原发模型目录](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup)。[还原脚本](../../../exports/visual-steering-1202/ops/restore_paired_expert.py)按相同张量复用 46k，其余按字节恢复并逐张量校验。45k 和 50k 额外与原文件逐个比较了整份 SHA-256。
- 当前条目描述打包范围。ModelScope 目录先发布，较大的权重、恢复尝试和轨迹分批传输；以公开树中的分片和回执为准。复现入口见[代码](../../../exports/visual-steering-1202/ops/paired_runs_archive.py)、[逐步记录](../../../exports/visual-steering-1202/ops/paired_runs_evidence.py)、[评测打包](../../../exports/visual-steering-1202/ops/paired_runs_traces.py)、[提示打包](../../../exports/visual-steering-1202/ops/paired_runs_prompts.py)、[大权重打包](../../../exports/visual-steering-1202/ops/paired_runs_experts.py)。

## 运行版本

[抽屉 6 次启动](archive-261214/drawer-configs.json)和[排序 45 次启动](archive-261214/sorting-configs.json)按训练及启动顺序保留解析后的 actor、data、步数、存档周期和恢复位置。共 15 个作业、51 份启动配置，含中断续训。机器路径用 $FAST、$DISK、$PROJECT、$RESULTS、$DRAWER 替代。

[现场版本清单](archive-261214/runtime.json)以 Git 分支中的 62f076f2 为参照。[运行版本差异](archive-261214/runtime-patch.json)保存服务器相对该版本的 11 份差异文件及 14 份未入仓的旧探针和加载配置，按 JSON 行列表连接并补末尾换行即可还原差异。主要差异是生产入口没有使用后期测试用的输入预取分支。需要复核时在该提交的副本查看补丁，先替换路径占位符。原项目入口和正在运行的训练均保持原样。

## 归档状态怎么看

- [状态表](archive-261214/receipts/status.json)中 `verified` 只列公开树中大小和 SHA-256 都已对上的批次，`awaiting_verification` 列正在打包、上传或待核的批次。两仓分别按路径去重，全部通过才会写入 `complete=true`。
- `evaluated-release` 包含 26 组正式评测实际加载的提示。5 组复用原始基座，6 组使用 4 个动作专家步点。45k、50k 从 `expert-finals` 还原，5k 见 `expert-5k`，46k 取原始公开目录。
- `drawer-evals`、`sorting-evals`、`legacy-evals` 和 `dev-evals` 对应上表。早期换种子时留存的部分批次归入 `supplement-evals`。教师接手和失败尝试归入 `attempts`，正监督仍按四份已发布的数据集选取。
- [补充试验打包](../../../exports/visual-steering-1202/ops/paired_runs_supplement.py)与[公开回执核对](../../../exports/visual-steering-1202/ops/paired_runs_receipts.py)使用同一批次表。完整轨迹按初始状态、终局结果、逐步记录及实际采集的图像保存，不补绘缺失帧。

## 已有数据集

用各自的 SHA256SUMS 和清单自身对照公开树，599 个文件均一致。保留这四份原始版本。

|数据集|校验文件数|内容|
|---|---:|---|
|[方块子任务](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Blocks-Ranking-Size-Subtasks)|267|原图和标记，50 条示教切出 150 段|
|[排序数据池](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Blocks-Ranking-Size-Pools-261209)|87|已收集标记与成功恢复，含前后段连接信息|
|[抽屉子任务](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Put-Object-Cabinet-Subtasks)|165|整轨迹、阶段和标注|
|[抽屉重抓](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Put-Object-Cabinet-Regrasp-261214)|80|完整专家、关键抓取段、特权重抓，按 1∶2∶3 采样|

本页保留可复现研究所需的训练、推理和评测资产。部署凭据、原始服务与登录日志、本机缓存和重复副本不进入公开仓库。大模型按推理权重留档，分布式训练器的大型本地分片留在服务器。
