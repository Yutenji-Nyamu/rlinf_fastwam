# GAR v1 抽屉评测归档

**[补档与原路径恢复](pi187/review198.md)**　117 引导版的 15 卷已按原编码重建，21,540 份快照均可从原仓恢复。

[ModelScope 原始评测](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-pi05-Evaluations-261214/files?path=gar-v1%2Fput_object_cabinet-261221) · [当次结果](64_matrix.md) · [逐局复盘方法](cases136.py) · [新版一步 GAR 录像说明](record142.md)

## 这批数据是什么

首版 GAR，2026 年 12 月 21 日北京时间 00:39–07:32，RoboTwin `put_object_cabinet`。每次用 10 步去噪生成 50 个动作，最多执行 700 步。每组使用同一批 192 个初景。下表数字为官方成功局数，权重步数按第二阶段计，k 是每个动作窗口允许的引导点上限。

| 权重 | k0 自主 | k1 | k2 | k3 | k4 |
|---|---:|---:|---:|---:|---:|
| 最后 50k | 182 | 171 | 169 | 173 | 173 |
| 最低 loss 44k | 186 | 172 | 174 | 175 | 176 |
| 90% 进度 45k | 182 | 168 | 177 | 176 | 173 |

共 2,880 局，原始成功 2,627 局，失败 253 局。归档记录原策略执行，后续教师接管和新版一步 GAR 的评测单独统计。

## 怎么看一局

在 `gar-v1/put_object_cabinet-261221` 内按需下载单包。以 `step-44000-k4.zip` 里的 `formal/A/seed-553/` 为例。

- `initial.json` 的任务指令、初始位姿和相机标定配合 `initial.png`、`final.png` 查看首末现场。
- `chunks.jsonl` 给出各段引导和执行起止。`input-0000.npz` 为首段头图、左右腕图、状态和动作提案，此后从 `input-0050.npz` 开始每 50 步一份。只统计实际下发动作时取前 `end - start` 步。
- `scorer.npz` 记录逐步仿真状态，`result.json` 用 `native_success` 读取官方判定。`formal/A/batches-g*.jsonl` 中按 `seed` 与从 1 开始的 `call` 查 `noise_seed`，用整数读取。

## 完整性

[上传回执](archive143.json)记录了 17 份文件共 7,414,314,939 字节。远端 15 个 ZIP 的 SHA-256 均与本地一致，README 和 index 已下载核对。15 组成功数、失败种子和请求数均与[原分析](cases136.json)一致。

原始逐局目录 35,940 个文件，7,417,638,230 字节。保留 18,660 个模型输入和输出记录、2,880 份逐步物理记录、5,760 张首末图、逐局和逐组元数据、批量请求记录。NPZ、PNG 保留原始字节，JSON 和 JSONL 中的部署路径换成占位符。归档未纳入服务器日志、模型权重或训练片段。

逐组核对初景集合、逐局结果、模型调用数、动作段数和噪声种子。每包的字节数、SHA-256、失败种子和模型请求次数见 [index.json](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-pi05-Evaluations-261214/resolve/master/gar-v1/put_object_cabinet-261221/index.json)。
