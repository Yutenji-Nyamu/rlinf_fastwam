# GAR 163 · 79k 快速操作里程碑

**[补档与原路径恢复](pi187/review198.md)**　149A 的 30k、45k 归到 A 组，和本页 79k 续训版分开。

**首选 gar154-one 第 79,000 步，指令前缀 `Style: fast.`，CFG 1。** 使用反应式执行，成功 189/192，成功步数中位数 205。需要再快一点时用 CFG 1.5，成功 188/192，中位数 197。

[全部成绩与失败现场](149_results162.md) · [评测加速](152_eval163.md) · [新版训练](153_queue163.md)

## 先取哪些文件

|用途|固定入口|内容|
|---|---|---|
|运行模型|[ModelScope 79k](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar154-style-79000) · [模型文件清单](model-pre163.json)|动作专家、引导掩码投影、模型配方、评测参数和说明，共 5 个文件。加载同仓冻结基座，推理权重大小 2,773,889,747 字节|
|恢复实现|[固定源码包](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/download/gar-style-fast-79k-20261224/GAR154-style79k-source.zip) · [校验值](source163.json)|894 份文件及 SHA256.json。包括原版数据处理、依赖清单、训练与推理、最新部署代码、超参数、loss 记录、初景及评测配置|
|取训练数据|[原始及恢复数据](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=gar%2F149) · [风格和恢复增量](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=gar%2F152)|延续风格训练使用的 24,784 个起点。再次核对了两版共 13 份公开文件。下一版 gar/159 单独维护|
|查视频与动作|[ModelScope 评测](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar163-dec24) · [各卷清单](packed163.json) · [完整性记录](audit163.json)|一卷一档，每卷对应固定的 192 个初景。41 卷均已验证。[按组查下载地址和哈希](assets170.json)|
|对照分析|[逐局结果](matrix162.json) · [复算代码](metrics162.py)|按权重、条件及初景配对。正数为成功步数，负数为失败步数|

## 训练来源和模型选择

在多任务基座上训练抽屉单任务专家 50k，然后训练一步 GAR 并选 48k，再用文字风格训练至 50k。此次从风格 50k 续训至 80k。79k 是风格阶段累计步数，实际追加 29k 次更新。[44k 里程碑](125_milestone154.md)与本版分别保存。

每 500 步记一次损失，追加的 60 份记录中 79k 最低，约 0.000276。另测了 72k 和 80k。每次生成 50 个动作，双臂共 14 维，一步推理，700 步上限。固定 192 个初景，normal 成功的 183 局，在 fast 1 下全部成功且逐局更快，配对中位数少 50 步。另救回 888、941、1097、1873、1957、1997。仍失败的三局是 562、1681、1895。

|79k 方式|CFG 1|CFG 1.5|CFG 2|
|---|---:|---:|---:|
|fast|189|188|160|
|careful|181|184|186|
|lift_high|184|172|162|

无风格文字成功 180 局，显式 normal 成功 183 局。结果沿用原评测，训练数据含部分评测场景的恢复示范。

## 分卷和质量

|内容|分卷|局数及视频数|执行步数|容量|
|---|---:|---:|---:|---:|
|79k 全部风格|11|2,112|621,220|6.15 GiB|
|72k、80k 两组对照|8|1,536|438,519|4.39 GiB|
|A 组从单任务专家重训|19|3,648|1,057,036|10.80 GiB|
|44k 高强度 careful 加测|3|576|328,638|2.84 GiB|
|合计|41|7,872|2,445,413|24.18 GiB|

推荐从 [79k fast 1](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar163-dec24/extension-79000-fast-1.zip) 和 [79k normal](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar163-dec24/extension-79000-normal-1.zip) 的同号初景看起。压缩包里的 `formal/A` 是历史仿真目录，实验分组看外层 ZIP 文件名和 group.json。

- `review142.mp4` 在策略重新观察及结束时更新三相机画面，中间只更新轨迹标记。用 `review142.json` 的 actual_rgb_steps 和 frame_steps 区分画面时间与动作时间。
- `executed142.npz` 是逐步执行动作和物理记录。首尾图、`input-*.npz`、`chunks.jsonl`、结果、评分和批次记录一并保留。反应式另有 `reaction.jsonl`，发生干预时还可能有原候选和引导候选。
- 全部 148,629 个压缩包条目通过 CRC，各卷核对 SHA-256、逐局结果、视频字节数、帧步对应文件和轨迹文件。公开目录不包含续训分片。

## A 组单独保留什么

A 组使用 20,080 个起点，直接从单任务 50k 专家重新训练。45k、48k、50k 各有自主、最多 1 至 4 点、反应式六档，50k 多一个旧规划器对照。推荐看 [A 组 50k 反应式](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar163-dec24/A-50000-reactive.zip) 与 A-50000-k0.zip。反应式从 179 提高至 186，救回 7 局，新增失败 0 局。源码包保留 A 组训练配方、损失和评测实现，按要求不上传 A 组权重。
