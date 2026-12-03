# 两卡更大batch实测（2026-12-03晚）

**本次B32最快：每卡micro16、累积1；31.11窗口/秒，比同次B16快37.6%。B64可以运行，但吞吐降至29.21窗口/秒，峰值整卡占用接近79GiB；按预先设定的收益条件，不继续B128。**

复用已验收的训练入口、Sidney模型、A2B100标记数据、H50/三图224、FULL_SHARD、FP32主参数/BF16计算及原优化器。仅覆盖benchmark的global/micro；每项4次真实更新，不保存。除去第1次，第2–4次取两rank较慢值；GPU活跃率每200ms采样，再按这3次更新的实际时间区间取均值。

| global / 每卡micro / 累积 | 秒/更新 | 窗口/秒 | 张量峰值GiB（5/6） | 缓存池峰值GiB（5/6） | 整卡峰值GiB（5/6） | GPU活跃率（5/6） |
|---|---:|---:|---|---|---|---|
| 16 / 8 / 1 | 0.708 | 22.60 | 38.06 / 38.06 | 66.23 / 66.20 | 67.93 / 67.91 | 74.5% / 80.7% |
| **32 / 16 / 1** | **1.029** | **31.11** | **46.34 / 46.35** | **67.06 / 67.13** | **68.77 / 68.83** | **90.6% / 91.2%** |
| 64 / 32 / 1 | 2.191 | 29.21 | 62.98 / 62.98 | 77.31 / 77.34 | 78.21 / 78.99 | 85.4% / 80.2% |

张量峰值是PyTorch allocated；缓存池是reserved（包含allocated）；整卡为nvidia-smi（还含CUDA等开销）。三者不相加。B16/32/64每卡分别取到11/15/33个GPU活跃率样本。显存满与吞吐高不是同一个指标，选择依据是每秒实际训练窗口数。

原固定B16的micro1/2/4/8测试仍保留在[MICROBATCH_BENCHMARK](MICROBATCH_BENCHMARK.md)。本表B16重新测为0.708秒，所有增益均以**本次**B16为分母。

## 正式训练如何使用这个结果

短测之后用户确认采用B32/micro16/累积1，已写入正式配置；保留50k更新和原LR日程，共160万个窗口。

| 正式预算选择 | 总供数 | 相对当前 |
|---|---:|---|
| 原B16 × 50k | 80万窗口 | 历史起点 |
| B32 × 25k | 80万窗口 | 供数相同，更新次数减半，LR日程需一起决定 |
| **当前B32 × 50k** | **160万窗口** | 保留更新次数，已应用 |

更大batch的50任务相关配方见[09](../../../docs/rpent_robotwin_pi05/visual_steering_20261202/09_TRAINING_AND_MULTITASK.md)。正式仍只有一次视觉＋语言SFT，等待完整joint及GRPO300。

## 源码与真实回执

- [汇总JSON](../public/global-batch-benchmark-1203.json)：每rank同步计时、allocated/reserved峰值、GPU采样量/均值及原始回执路径。
- [sweep入口](benchmark_batch_sweep.py)沿[launch_sft.sh](launch_sft.sh)与[acceptance_driver.py](acceptance_driver.py)，独立namespace顺序运行；[benchmark worker](visual_sft_benchmark_worker.py)仅包裹原更新函数。
- 物理H100 5/6，在完整CP146后接卡；20:03:42–20:09:28，三项含初始化与清理总计345.8秒，各项4步和namespace清理均完成。原GRPO队列自动续回。
- GRPO于20:28:39完整保存新CP147，合并权重与两rank分片均已核实。[交还回执](../public/grpo-return-batch-1203.json) · [最新曲线](../public/grpo-1203/curves.html)。

本次短测的适用范围见[RESEARCH_CAVEATS](../../../docs/rpent_robotwin_pi05/visual_steering_20261202/RESEARCH_CAVEATS.md)。
