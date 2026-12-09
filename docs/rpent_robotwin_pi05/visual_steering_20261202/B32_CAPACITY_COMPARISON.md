# 双卡训练中，留多少层的前向结果更快

尺寸排序使用 18 个联合层处理视觉语言和动作序列。保留某层的中间张量，反向时可以直接使用；对其启用激活检查点，显存会降低，反向时需要重做该层的部分前向运算。这里的层数专指这 18 个联合层。模型权重、提示长度、训练窗口数和精度另行控制。[PyTorch 激活检查点说明](https://pytorch.org/blog/activation-checkpointing-techniques/) · [实际选择的层](../../../exports/visual-steering-1202/training/size_activation_policy.py)

| 候选 | 保留的联合层 | 每卡一次前向的窗口 | 每次权重更新累计 |
|---|---|---:|---:|
| 当前路径 | 第 3、6、9、12、15、18 层 | 16 | 两卡各做 1 次，共 32 个窗口 |
| 全保留 | 全部 18 层 | 16 | 两卡各做 1 次，共 32 个窗口 |
| 全保留、小批 | 全部 18 层 | 8 | 两卡各做 2 次，共 32 个窗口 |

**为什么小批可能省显存，又可能变慢？** 一次只过 8 个窗口，单次前向留下的激活更少。两卡使用 PyTorch 的 FULL_SHARD，各自持有一部分权重；每个分片模块运算前，各卡通过 all-gather 拼出这次需要的权重。两次前向会重复部分权重通信。RLinf 在首个微批的反向里暂缓梯度同步，到最后一个微批才把两卡梯度合并并切回各自的分片，然后优化器只更新一次。暂缓同步也可能让尚未切分的梯度多占一些显存。要比较的是**同样 32 个窗口从开始到更新完成的时间**。[PyTorch FULL_SHARD 与 no_sync](https://docs.pytorch.org/docs/2.7/fsdp.html#torch.distributed.fsdp.ShardingStrategy) · [实际训练循环](../../../exports/visual-steering-1202/training/upstream/rlinf/workers/sft/fsdp_sft_worker.py)

## 怎么测

从一个正式任务提示作业读取已解析的模型、数据和优化器配置。每卡截取两份真实的 16 窗口批次，保存在试验目录，用于各方案重放。两卡使用不同样本。各方案共享模型起点、每个窗口的原图与状态、H50 动作和每步的扩散噪声与时间。沿用正式配方关闭图像增广，两次校验更新额外记录模型实际读到的图像、掩码、指令和状态哈希。每个方案使用独立 Ray 命名空间，不写正式模型目录。[比较入口](../../../exports/visual-steering-1202/training/size_batch32_trial.py) · [训练与记录](../../../exports/visual-steering-1202/training/size_batch32_probe.py)

实际训练 worker 完成前向、反向、微批累积、同步、裁剪、优化器及学习率更新。头两次更新记录全部提示梯度和参数增量，使首次学习率为零的作业也有可比较的非零更新。之后预热 3 步，再对 8 个完整更新计时。取每步两卡较慢一侧的墙钟时间，按总窗口数计算吞吐。每卡分别记录峰值已用显存和 PyTorch 缓存分配器的峰值保留量。冷启动、载入固定样本、验算和可选的额外 profiler 更新都在计时之外。固定样本来自正式数据加载器，吞吐覆盖 GPU 训练和输入搬运。长训练的墙钟还包含新数据读取、调度和存档。[正式训练耗时](83_SORTING_SPEED_AND_SAVING.md)

同样的输入在不同微批形状下会经过不同的矩阵归约。结果同时列出首步损失差、完整梯度和真正更新量的余弦相似度、相对 L2 差及最大元素差。包含分母为零的度量单列为空值，原始范数照记。若某一档确实 CUDA OOM，保留对应 rank 的错误、显存记录和命名空间清理回执，再降到下一个微批。256 行可按同样口径测到每卡 4、2 或 1，始终保持全局 32。[PyTorch 数值精度说明](https://docs.pytorch.org/docs/2.7/notes/numerical_accuracy.html#batched-computations-or-slice-computations)

部署目录下可执行：

```sh
python -u training/size_batch32_trial.py \
  --job /data2/chenyiteng/results/size-ranking-1207/training/prompt-task-32 \
  --output /data2/chenyiteng/results/size-ranking-1207/checks/b32-full18-r1 \
  --profile
```

选现有权重可加 `--checkpoint <完整提示断点>`。从相同多任务基座测 256 行时改用一个新输出目录并加 `--prompt-length 256`。结果在每次试验目录的 `comparison.json`；有 `--profile` 时每卡另有一份完整 B32 的时间线。

## 正式作业怎样使用结果

测量时加 `--install-exact /data2/chenyiteng/results/size-ranking-1207/checks`，从两次更新的梯度和参数增量逐元素一致的候选里选择吞吐最高者。每张卡需有至少 5% 且至少 2 GiB 的估算物理余量，按缓存峰值和计时结束时的设备余量计算。改变微批形状引入的数值差先读取完整梯度及更新比较，确认为等价的候选可以用 `size_batch32_policy.py` 的 `--reviewed <候选名>` 加入同一次选择。[选择器和每微批随机数实现](../../../exports/visual-steering-1202/training/size_batch32_policy.py)

新启动的单任务提示作业按提示行数、基座、优化器类别、视觉配方和分片精度匹配结果，并在该次启动目录写入 `batch32-choice.json`。需要累积时，模型按原顺序一次抽取整卡 16 个窗口的噪声与扩散时间，再依次切给各个真实微批。对每卡 1、2、4、8、16 的回归用例验证了抽样结果和更新结束后的随机生成器状态。[针对性检查](../../../exports/visual-steering-1202/training/test_size_batch32_policy.py)
