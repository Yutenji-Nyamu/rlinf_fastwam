# 三个槽 2 延长至四万步后的实测

这是延长计划立项时的记录。12 月 12 日实际完成小块 40,000 步、中块和大块各 30,000 步。最终评测清单以[三段训练与切换](113_SLOT2_PRIVILEGED_SORTING.md)为准。

小、中、大块各 40,000 步，先训练完三者，再用相同的 192 个场景分别评最终、最低 500 步均值和靠近 90% 的三套组合。原 30,000 步余弦和新增 10,000 步的尾学习率 0.001 在三份配方中一致。小块沿用自己的断点，中块和大块首次训练各自由冻结槽 1 复制两张独立软提示。三份真实配置生成结果均为每卡 B16，六个完整层，额外前馈投影为空，注意力分数融合开启。[训练与评测入口](../../../exports/visual-steering-1202/ops/size_slot2_jobs.py)

## 正式整步速度

小块在先前原生实现第 23,001–24,500 步平均 1.4144 秒，采用融合后的第 28,001–29,500 步平均 1.3274 秒。两段各有 1,500 个正式更新，含其中的例行存档，整步耗时缩短 6.2%。它们处于不同训练区间。相同权重、批次及随机数的独立复测为 1.3600 → 1.2829 秒，经过连续两次更新，loss、全部槽 2 梯度和参数更新逐值一致。融合只在已验证的双槽联合注意力形状和精度上启用。[受控试验与采用条件](116_SLOT2_WHOLE_STEP_TRIALS.md)

本轮在完整 29,500 步保存后重新加载正式作业，在续训时对一次正常更新做双卡采样。阶段按 CPU 发起算子的时间分类，同一阶段并行的 GPU 时间取并集。算子表另列单卡累计时间，通信的累计量和实际等待量分别报告。全程步速取正常生产日志，性能采样仅用于归因。[从 GPU 时间线生成报告](../../../exports/visual-steering-1202/ops/size_slot2_fused_profile.py) · [双卡摘要](../../../exports/visual-steering-1202/public/slot2-fused-production-profile.json)

## 融合后的耗时排序

计数 29,512 的正式更新中，两卡在反向前的 GPU 活跃时间为 411–419 ms，反向为 824–831 ms。两卡都记录到分数融合在正向调用 18 次，反向重算时再调用 12 次。每卡反向前的主要本地算子为普通矩阵乘 132–135 ms、拷贝 61–62 ms、注意力批量矩阵乘 48–50 ms、逐点乘 42 ms、分数融合约 31 ms、softmax 约 27 ms。

反向累计算子中，普通矩阵乘 230–231 ms、逐元素运算约 224 ms、拷贝与类型转换约 127 ms、注意力矩阵乘 122–123 ms、softmax 约 66 ms。普通矩阵乘中，真正的线性层求导约 141–143 ms，另有 88–89 ms 是反向重跑前向时的矩阵乘。注意力矩阵乘也分为约 89 ms 求导和 33–34 ms 重算。两卡反向通信累计 125–148 ms，但同期没有其他 GPU 工作的部分只有 13–21 ms。各项累计能重叠。[NVIDIA GPU 性能分析指南](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

## 下一批候选与优先级

| 优先 | 在哪一步 | 重复工作、证据与试法 |
|---|---|---|
| 1 | 将注意力分数的梯度传回点积 | 正式代码先把梯度转 BF16，再乘比例。设备时间分别约 19 ms 和 13 ms，整张约 1 GiB 的 BF16 表被写出再读回。可融合这两个逐点算子，保留中间的 BF16 舍入。约 31 ms 是现在两项总成本，单步实际省时会更小。[当前反向实现](../../../exports/visual-steering-1202/training/size_slot2_attention_trial.py) · [PyTorch 算子融合](https://pytorch.org/blog/why-is-pytorch-compile-so-fast-kernel-fusion/) |
| 2 | 将注意力概率的梯度传回分数 | softmax 求导前的逐点乘约 37 ms，随后的反向算子约 48 ms。每行有 2,042 个位置。可先只减少两步间的临时整表读写，再比较相同归约顺序下的梯度。改用其他归约顺序需要重新做数值对照。两步作用于概率，与上一条的分数缩放处在不同部位。[PyTorch CUDA softmax](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/SoftMax.cu) · [Triton 按行融合](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) |
| 3 | 反向重做前向的层 | 当前保留六个完整层。其余层的重算中，普通矩阵乘约 88–89 ms，注意力矩阵乘约 33–34 ms。先逐层比较保留对象的字节数和省下的重算时间，再把一个完整层的缓存预算改为保存其他层中最贵的运算结果。比较峰值显存、分配重试和整步时间。前次额外堆两层投影变慢，仍处于关闭状态。[选择性激活重算](https://pytorch.org/blog/activation-checkpointing-techniques/) |
| 4 | 注意力前后对每个位置做归一化 | 正式步中，平方求导里的乘法约 14 ms，关联拷贝约 6 ms，均值求导里的除法约 5 ms。这些通用算子可能服务多个模块，先单独归属图文端的普通 RMSNorm。若归属成立，可将缩放、逐点运算及局部归约融合，保留 FP32 累积和转换边界。动作端还带条件输入，分开验证。[Liger-Kernel](https://github.com/linkedin/Liger-Kernel) · [Triton 归一化求导](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html) |
| 5 | 每层合并图文端和动作端的 Q、K、V | 两路分别生成查询、键和值，然后按序列拼起来。前向所有拼接约 13 ms，反向重算中一类拼接约 8 ms。先查这三处实际占比，再考虑让投影写入目标切片，避免新分配和复制。矩阵乘使用什么布局、反向是否又补拷贝，都要把完整一步算进去。[联合层源码](../../../exports/visual-steering-1202/training/upstream/openpi/models_pytorch/gemma_pytorch.py) · [CUTLASS 矩阵乘的数据布局](https://docs.nvidia.com/cutlass/media/docs/cpp/efficient_gemm.html) |

这些是按证据和改动范围排的候选。前两项优先于通信和供数。本次正式运行的算法改动仍是已验过的分数融合。新的实现以同断点、同窗口、同动作和噪声对比两次更新的 loss、完整提示梯度及更新值，再按重复测得的整步收益决定是否采用。
