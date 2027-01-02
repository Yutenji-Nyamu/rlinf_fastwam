# 146 · 一步 GAR 在抽屉任务达到 186/192

**[补档与原路径恢复](pi187/review198.md)**　143 的 30k、45k 独立补档，仍以本页 48k 为里程碑。

2026-12-22 · RoboTwin `put_object_cabinet` · 作业 `gar143-one` · 共训练 50,000 步，选取第 48,000 步。该断点最近 500 步平均损失最低，也在反应式评测中得分最高。

**保留 48k 反应式作为里程碑。** 同一份权重，完全自主成功 184 局，反应式成功 186 局。19 局收到了指引，其中 4 局转好，2 局转坏。反应式通过仿真特权预演决定何时提供目标，执行的是模型重新生成的动作。这里单列此前的[软提示方案](../drawer192/README.md)。

## 阅读顺序

|想做什么|入口|
|---|---|
|先分清谁受益、谁受损|[逐类分析和对照实验](94_cases146.md) · [65 局逐项记录](96_episodes146.md)|
|复算各组分数与耗时|[19 组结果](92_results145.md) · [数据](results145.json) · [原始记录复算](audit145.py)|
|复用权重或重建训练|[环境、数据、训推代码和加速](95_runtime146.md) · [部署文件索引](runtime146/sources.json) · [文件校验值](runtime146/files.json)|
|理解设计决策|[从头重训的原因](90_run143.md) · [反应式决策](91_reactive143.md) · [恢复轨迹与删点](route142.md) · [显示复用](83_render.md)|
|修改或重建案例网页|[轨迹提取](case146.py) · [逐局注解](notes146.tsv) · [生成器](build146.py) · [页面](viewer146.html)|

## 下载

- [48k 推理权重](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar143-one-48000)包括 210 个训练张量、加载配置、训练配方和评测摘要。搭配同仓 Sidney 基座使用。推理文件 2,773,889,747 字节，五个文件已逐个回读。断点的 48k 指引导训练步数。
- [自主父权重 50k](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar117-raw-50000)用于初始化训练。末步优化器和 48k 推理文件分开保留。
- [108 条示范](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221)和复现附件现已公开。训练和复现还原见[数据说明](dataset143.md)及[三个评测依赖](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=reproduction%2Fgar143-one-261222)。
- [19 组原始评测](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar143-one-261222)与训练数据分目录存放。每组单独一个 ZIP，另附说明和索引，共 11,617,592,259 字节。3,648 局包含视频、决策、动作和物理状态。远端目录中 21 份文件大小和 19 份 ZIP 的 SHA-256 均已核对。

## 这次能得出什么

三份权重在同一批 192 个初景上，自主合计 541/576，反应式 555/576。61 局实际给点，86 个窗口共下发 277 个目标，270 个走到了目标时刻。单靠干预次数无法衡量收益。松爪和防推贡献了七次净成功，重抓两次救回、两次损失。先查候选动作是否做到了要求，再决定是否接管。

48k 的四次救回均与新增恢复示范共用初景。三份权重的 19 次救回中有 8 次来自恢复池之外的初景。增益按配对局计数，同一个初景可能在不同权重下出现多次。下一次对照保持权重、初景、噪声和 700 步上限相同，重点记录原来成功的局是否受到影响。
