# 尺寸排序训练的一步花在哪里

双卡各取 16 个动作窗口，合计 B32。前向把三相机、状态和文字变成动作预测，计算它与示教动作之间的 loss。反向用这次预测的中间结果求梯度。最后优化器用梯度更新参数。取数据和写检查点还会占用训练的墙钟时间。

## 已应用的显存优化

原设置为节省显存，会在反向时重新计算部分前向层。现在在 18 个联合层里保留第 2、5、8、11、14、17 层的结果（从 0 计数）。反向直接复用。动作专家从 16,000 步完整断点开始按此方式训练，5、6 卡各自写出了生效层和每卡 16 个窗口的记录。32 行提示此前已在正式训练采用，生产中位数从 0.940 降到 0.864 秒/步。8 和 16 行续训及后续相同配置沿用此入口。[优化代码](../../../exports/visual-steering-1202/training/size_activation_policy.py) · [生产回执](../../../exports/visual-steering-1202/public/size-production-activation.json)

动作专家用同一 16k 权重、固定批次和相同噪声，交替运行两种设置，每种记录 20 次更新。下表为两卡中较慢卡单步计时的中位数，各阶段分别取中位数。读数据及常规存盘在这个短测之外。

| 动作专家 B32 | 原设置 | 保留六层 |
|---|---:|---:|
| 前向与 loss | 0.281 秒 | 0.276 秒 |
| 反向 | 0.571 秒 | 0.505 秒 |
| 裁剪梯度、更新及清零 | 0.021 秒 | 0.021 秒 |
| 单步实测 | 0.872 秒 | 0.804 秒 |
| 每卡峰值分配显存 | 32.69 GiB | 46.76 GiB |

单步缩短 7.8%，主要省下反向时的重复计算。两个固定批次的 loss、693,422,112 个动作专家参数的梯度及实际优化器更新后的参数均逐值相同。第一次动作专家短测因临时输出目录缺失而在前向前退出，修正后从完整断点重测。正式进程恢复后已走 719 步，最近 200 步间隔的中位数为 0.849 秒，16,500 步评测权重已落盘。[短测回执](../../../exports/visual-steering-1202/public/size-action-activation-dec8.json) · [正式更新记录](../../../exports/visual-steering-1202/public/size-production-activation.json) · [测量入口](../../../exports/visual-steering-1202/training/size_recompute_probe.py) · [PyTorch 梯度检查点](https://docs.pytorch.org/docs/stable/checkpoint.html)

## 后续优化与依据

1. **后台存档优先。** 动作专家前一万步存了 20 次，平均每次等待约 53 秒，共约 18 分钟。可把同一步的模型、优化器和随机状态复制到独立主存，在 GPU 训练下一步时由后台写盘。只在完整写出后更新最新和最佳指针，并用恢复后的下一次更新验证一致。复制到主存仍有开销，端到端收益需实测。[PyTorch 异步存档](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)
2. **反向和多卡通信。** 现有轨迹里能看到矩阵乘、FSDP 取回分片参数和规约梯度。调优先看 GPU 时间线上哪些通信让下一层等待，再测提前取下一层参数能否和当前层计算重叠。另一候选是联合层的 eager attention 改用兼容掩码的融合注意力，需单独比较输出、梯度和实际耗时。嵌套的框架与 NCCL 事件会覆盖同一段时间，直接相加会重复计数。[PyTorch FSDP](https://docs.pytorch.org/docs/stable/fsdp.html) · [PyTorch Profiler](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) · [FlashAttention](https://arxiv.org/abs/2205.14135)
3. **主存缓存解码图像。** 此任务曾用约 60 GiB 主存把单图读取从 4.08 毫秒降到 0.19 毫秒。现有训练的预取已遮住大部分读取，32 行提示只有约 3% 的主线程采样落在等数据，整步潜在改善较小。

正式训练已采用保留六层。12 月 9 日的[后台存档端到端实测](79_SIZE_HOST_CHECKPOINT.md)完成，生产队列继续使用原生存档。通信预取、融合注意力和全量图像缓存仍是候选。
