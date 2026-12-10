# 方块排序训练的显存与主存

用 256 行 Muon 的真实 B32 形状比较保留投影、重算与主存搬运。逐步对照速度、显存、损失、梯度与更新。训练和评测使用同一对卡，短测在完整评测波次之间进行。

一步训练的数据流是读取图像特征、语言、关节状态与带噪动作，依次前向经过 18 个联合层，根据 50 个动作位置算 loss，反向求提示梯度，再由 Muon 更新提示。每层先做注意力，随后图文前馈从同一份输入算两支大投影，一支经 GELU 得到门控值，与另一支相乘，再投回模型宽度。这部分的前向线性投影约 89 ms；每步总前向约 342 ms、反向约 590 ms、优化器约 2–3 ms。融合 GELU 与乘法能省中间张量的一次写回和读取，实际整步收益还取决于它们占了多少时间。[NVIDIA GEGLU](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.fusions.fused_bias_geglu.html)

现用设置给 6 层保留完整中间结果，另给 8 层保留两支昂贵的投影。每卡每支投影为 16 × 1,224 × 16,384 个 BF16 数，每层两支约 1.20 GiB。若放在主存，一步还需传出与传回这 1.20 GiB。对照使用同一 1,600 步断点、真实 B32、相同两批观测和动作噪声，核对连续两次的 loss、全部提示梯度与更新后参数；轮换测试次序。主存方案用专用 CUDA 流、固定页内存和事件，让传输尽量与注意力计算重叠，记录实际双向搬运量。旧的 32 行实验已有全留 18 层时每卡 B16 超显存、改两次 B8 后吞吐反降的实测。[旧版测量](94_ACCELERATION_SCOPE_AND_MEASUREMENTS.md) · [Megatron 分阶段迁移](https://docs.nvidia.com/megatron-core/developer-guide/0.20.1/user-guide/features/fine_grained_activation_offloading.html) · [PyTorch CUDA 流](https://docs.pytorch.org/docs/stable/notes/cuda.html)

## 双卡 256 行原生更新实测

同一完整 Muon 断点，两卡各 16 个窗口，每项计时 8 步，并倒序再测一次。固定输入的连续两次更新逐值对齐，包括三相机特征、噪声与时间、loss、全部 786,432 个提示梯度及更新后的权重。

| 额外存放的投影 | 第一次 / 倒序整步秒数 | 双卡最低驱动可用显存 | 决定 |
|---|---:|---:|---|
| 显存里保留现用 8 层 | 0.947 / 0.994 | 约 5 GiB | 正式续训 |
| 增至 10 层显存 | 0.946 / 0.948 | 0.89 GiB | 首次收益约 0.05%，余量过小 |
| 保留 8 层，另外 2 层经主存 | 0.943 / 0.942 | 0.37 GiB | 省下重算，同时产生传输、回填缓冲和设备分配器预留 |
| 保留 8 层，另外 4 层经主存 | 1.425 / 1.003 | 0.54 GiB | 两次均慢 |

主存两层的每卡计数表明，整个正序试验实际传出、传回各 31.08 GiB；两层两支投影每更新单向约 2.39 GiB。主存容量充足，主存方案的主要成本是总线带宽和及时回填。十层时驱动余量不足继续加两层，跳过十二层。上一版已验证的整步 5.29% 收益继续用于排序 Muon。[实测原表](../../../exports/visual-steering-1202/public/size-sort-memory-comparison.json)

## 把反向再拆一层

实际 256 行全更新的一次 GPU 轨迹按发起算子的自动求导区域归类。两卡逐元素运算 191/191 ms，密集矩阵乘 159/158 ms，通信 97/117 ms，复制与类型转换 87/87 ms，注意力批矩阵乘 70/70 ms，softmax 系列 36/36 ms。这些是各 GPU 内核的累计时间，通信可以和计算重叠。通信与其他设备工作完全错开的时间只有 12/20 ms。

1. **注意力分数矩阵**。每卡每层这一块的形状为 16 × 8 × 1,530 × 1,530。反向区内，单是此尺寸的 FP32 转 BF16 与反向转换，两卡合计口径分别为每卡约 34.4、34.6 ms。另有加掩码约 21 ms、softmax 链的逐元素乘约 21 ms。优先在同一张量上考查将缩放、掩码与转换合为核，保留原精度、掩码和舍入位置，再作逐值及整步对照。未采纳改变梯度的融合后端。[精度与注意力](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)
2. **前馈门控**。每层注意力结束，两支投影扩大宽度，再算 GELU、相乘、投回。反向时同一门控张量的乘法约 28.6 ms、GELU 求导约 11.0 ms。可优先尝试合并门控求导，节省读写；前向已有的 89 ms 是投影本身，不能计作可省空间。[NVIDIA 门控融合](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.fusions.fused_bias_geglu.html)
3. **密集乘法**。两个最重的前馈矩阵乘求导累计约 88.5 ms，它们承担实际求导。当前已将容易重做的前向投影按选择存下，再增层的收益见上表。与通信预取、2–3 ms 的优化器相比，优先处理前两项的大张量读写。[GPU 原始分项与张量形状](../../../exports/visual-steering-1202/public/size-sort-256-operators.json) · [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html)
