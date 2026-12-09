# 尺寸排序训练的单步耗时与两级存档

正式训练每次更新用 32 个动作窗口。双卡各跑 16 个窗口一次，或每卡跑两个各 8 窗口的微批，都会产生一次全局 B32 更新。后者让最多同时驻留的激活减少，但会增加模型调用和权重通信次数。速度按一个完整的优化器更新计量，包含反向、梯度归约和参数更新。[DeepSpeed 批量定义](https://www.deepspeed.ai/docs/config-json/#batch-size-related-parameters) · [本项目双卡对照](../../../exports/visual-steering-1202/training/size_batch32_trial.py)

## 一步里哪些地方可优化

| 环节 | 发生的事情 | 本项目的对照办法 |
|---|---|---|
| 前向 | 每层根据输入和权重生成中间张量，最后计算动作损失 | 用相同训练图像、动作、扩散噪声和时间步 |
| 反向 | 根据中间张量求梯度。被释放的中间结果到这里要重新算 | 比较联合层保留 6／18 层，记录每卡显存和完整 B32 的耗时 |
| 权重通信 | FSDP 将权重分存两卡，计算一个模块前需通过 AllGather 临时拼回它的权重。如果反向前权重已分片，要再次取回 | 在真实 GPU 时间线上算取权重与其他实际工作重叠多久。可在计算本层时提前请求下一层；需同时观察显存和整步耗时 |
| 更新与存档 | 每一步更新优化器；到保存间隔才导出模型及续训状态 | 提示与动作专家采用各自的保存频率 |

PyTorch 的通常行为是保留反向需要的张量。显存吃紧时可以对选定计算启用激活检查点，以额外前向运算换空间。排列任务此前把 18 个联合层中的 6 层保留下来，32 行提示同批实测 0.889 → 0.814 秒/步，额外预留约 14.6 GiB/卡。动作专家从 0.872 → 0.804 秒/步。全留、更小微批的速度必须实测。[PyTorch 激活检查点](https://pytorch.org/blog/activation-checkpointing-techniques/) · [PyTorch FSDP](https://docs.pytorch.org/docs/stable/fsdp.html) · [前轮逐步计时](83_SORTING_SPEED_AND_SAVING.md)

旧时间线中，两卡 AllGather 核各累计约 623／644 毫秒，其中有与其他核重叠的时间。新分析器去除 Kineto 为同一物理核附加的标记，计算通信区间的并集，以及其中有／没有其他设备工作并行的时长。通信独占区间仍需结合端到端更新判断预取收益。[时间线分析程序](../../../exports/visual-steering-1202/training/size_collective_timeline.py)

## 两级存档

提示以前每 100 步保存一次，8／16／32 行的历史中位前台开销约 21–23 毫秒。动作专家每 500 步生成一个约 55.27 GB 的原生断点，包括 16.57 GB 推理权重和两卡续训分片。热盘 /data 保留最新及最低窗口 loss 的完整状态；慢盘 /data2 每 1,000 步留完整历史，中间 500 步留推理权重。后台只归档最终要保留的部分，单个千步区间约 71.84 GB，原做法写入约 110.54 GB。[原始容量与计时](../../../exports/visual-steering-1202/public/size-budget-and-speed-dec09.json)

试用路径先由训练进程在 /data 提交可重载的完整断点，再由独立进程复制到 /data2。归档完成后才释放已到期的热盘副本。已在 Linux 上用小断点演练旧格式续训、写完与发布指针间的中断、慢盘归档重试、空间不足和两进程竞争。[存档实现](../../../exports/visual-steering-1202/training/size_tiered_checkpoint.py) · [可复跑样例](../../../exports/visual-steering-1202/training/check_size_tiered_checkpoint.py)
