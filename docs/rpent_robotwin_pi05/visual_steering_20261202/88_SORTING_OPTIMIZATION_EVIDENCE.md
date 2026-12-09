# 尺寸排序训练，把时间花在哪些运算上

## 双 H100、全局 batch 32 的实测

| 路线 | 从现有记录能直接读出的结果 |
|---|---|
| 动作专家，18 个联合层留 6 层激活 | 固定真实输入，整步中位数 804 ms。反向 505 ms、前向 276 ms、更新 21 ms。留 0 层时反向 571 ms，两个方案的 loss、梯度和更新逐值相同。约 66 ms 的差异可直接归因于少做激活重算。[原始计时与核列表](../../../exports/visual-steering-1202/public/size-action-activation-dec8.json) |
| 32 行双端软提示 | 留 6 层的生产主线程采样中，53.8% 落在反向，36.2% 落在前向及等待读取 loss。独立设备时间线中，两卡 all-gather 与其他运算无重叠的时间分别为 19、46 ms，另有 92、164 ms 同时在算。留 12 层的完整 B32 吞吐由 39.05 升至 42.20 窗口/秒，梯度和更新逐值相同。[主线程采样](72_SFT_STEP_AND_COST.md) · [设备时间线](../../../exports/visual-steering-1202/public/size-sorting-phases-dec09.json) · [吞吐对照](B32_CAPACITY_COMPARISON.md) |

动作专家正式第 32,501–34,500 步含四次存档，平均每步 991 ms。其中训练 worker 851 ms、存档摊销 114 ms、其余 27 ms。全段实得 32.28 窗口/秒。下列内核数字都来自固定 B32 的单次更新，采用**各卡累计运行时间**，跨流重叠会使总和超过墙钟。[近期正式墙钟与原始时间线归因](../../../exports/visual-steering-1202/public/size-fixed-training-cost-dec09.json)

**计算最重的是矩阵乘。** 32 行留 6 层，分别将两卡的 12,865、12,883 个设备事件逐一关联到启动它们的 PyTorch 算子。普通矩阵乘每卡 294–299 ms，批矩阵乘另占 57–58 ms，softmax 39 ms。按最内层算子看，`mm` 单项 264 ms，复制 `copy_` 109–110 ms，逐元素乘 `mul` 105 ms。动作专家的另一份 trace 中，仅前 16 名里的四个 `nvjet` 和一个 CUTLASS 矩阵核就累计 239–240 ms/卡。旧汇总遗漏 `nvjet` 且双计通信包装事件，已据实际物理核重新解读。[提示设备算子明细](../../../exports/visual-steering-1202/public/size-fixed-training-cost-dec09.json) · [动作专家核列表](../../../exports/visual-steering-1202/public/size-action-activation-dec8.json)

三路图像逐个进入 SigLIP，所得特征与文字组成前缀。18 个联合层各自执行两塔 Q/K/V 投影、拼接后的注意力、各塔输出投影和门控 MLP。反向计算投影的梯度，激活检查点还要重建中间量。现存 trace 的矩阵形状与模块字段为空，无法可靠地将 264 ms 精确分给视觉塔、MLP、Q/K/V 或反向重算。[联合层实现](../../../exports/visual-steering-1202/training/upstream/openpi/models_pytorch/gemma_pytorch.py) · [训练掩码与动作目标](../../../exports/visual-steering-1202/training/upstream/openpi/models_pytorch/pi0_pytorch.py)

## 两种冻结的边界

| 能复用到哪里 | 动作专家 | 任务提示、指导提示 |
|---|---|---|
| 三相机经过冻结视觉塔及投影后的特征 | 可以。图像输入与视觉权重均固定。 | 同样可以。可训练提示插在图像编码**之后**。原图和带点图分别按实际像素建缓存。 |
| 图像与文字经过 Gemma 后，各层供动作塔读取的 K/V | 可以。前缀在注意力掩码下只看前缀，动作噪声、时间和可训练动作塔均不会改变它。 | 前缀包含正在更新的提示，每步都会改变。即使基座和排序提示冻结，前方正在训练的指导提示仍须经 Gemma 反传。 |

冻结的视觉编码器在输入也无梯度时已经省掉常规反向。它仍在每次读取同一帧时执行前向。动作专家目前每个窗口采**一个**噪声和时间，只跑一次联合训练前向。整段前缀复用的机会来自重复取到同一观测，以及避免联合反向中的多余重算。官方推理已有“先算前缀 K/V，再用动作塔读缓存”的路径，可以复用其位置和掩码定义。[部署的提示插入点](../../../exports/visual-steering-1202/training/size_prompts.py) · [动作专家训练范围](../../../exports/visual-steering-1202/training/size_worker.py) · [OpenPI 官方实现](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/pi0_pytorch.py) · [PyTorch 梯度记录规则](https://docs.pytorch.org/docs/2.11/notes/autograd.html#setting-requires-grad)

## 下一步优先级

1. **先试共享的视觉特征缓存。** 对官方 50 条原图，按 23,170 帧、每帧 3×256×2048 个 BF16 数估算，约 68 GiB 主存可容纳全部特征。首先取真实输入核对特征输出 dtype 与张量相等性，缓存按基座、图像预处理、相机与实际帧区分，保留模型现有的掩码。比较命中时少做的三次视觉前向与新增主存传输，再把一次建缓存时间摊入剩余训练。此前预取已掩盖大部分原图解码时间，此项直接省 GPU 视觉计算。[输入尺寸与 patch](08_RECIPE_SOURCE_MATRIX.md) · [帧数和等数据时间](72_SFT_STEP_AND_COST.md)
2. **动作专家再试整段前缀缓存。** 先将冻结前缀独立运行一次，按层产出 K/V，再以实际噪声和时间完成动作塔训练。缓存键还需包括实际文字 token、状态编码和有效位。沿用训练态及梯度上下文实现动作分支，直接调用推理入口会关闭梯度。第一步验证同一批的动作预测、loss 与动作塔全部梯度，再决定是否把前缀缓存扩到整个数据集。与第 1 项比较增量收益，二者的时间节约有重叠。[OpenPI 的前缀缓存与动作分支](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/pi0_pytorch.py#L376-L459)
3. **提示路线再试融合注意力。** 部署的联合层显式调用 eager attention。已测到批矩阵乘与 softmax 合计约 96–97 ms/卡，其中包含必需计算。保留原有 padding、前缀可见关系、缩放和分组查询，测试 SDPA 能否在该输入形状上调到融合核并减少中间矩阵读写。比较同批提示梯度、更新、GPU 峰值和整步速度，32、256 行分别判断。[PyTorch SDPA 的内核选择和数值差异](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html) · [FlashAttention 原文](https://arxiv.org/abs/2205.14135)

三个候选均未计入当前加速。衡量采用现有比较方法，固定原图、动作、噪声、时间和权重起点，报告预热后完整更新的窗口/秒，并单列一次性成本。[现有 B32 比较入口](../../../exports/visual-steering-1202/training/size_batch32_trial.py)

### 为什么先试缓存

50 条示教的同一帧会被多次读取。冻结视觉编码器并关闭随机图像增强时，同一输入可取预先算好的特征。用主存缓存属于迁移学习中已有的特征提取做法。两卡动作专家的最近 2,000 步里，85.8% 的墙钟在训练 worker，因此直接省掉一次视觉前向能同时惠及训练和提示路线。同一数据量的一遍约 724 步；应把首次写入 68 GiB 缓存的时间摊入本轮剩余步数，比较实际完训时间。[迁移学习的特征预计算](https://keras.io/guides/transfer_learning/) · [本项目的输入设置与 B32 试验](../../../exports/visual-steering-1202/training/size_batch32_probe.py)

通信预取已掩盖大半等待。32 行轨迹两卡各有 19／46 ms 的取权重运算期间没有其他计算同时执行。两卡并行，这些毫秒需按卡和关键路径解释。更积极预取会提前占用下一层的显存。若正式续训出现通信空洞，再用相同的物理时间线定位。逐元素乘和张量复制也值得留意，可先定位重复的类型转换和连续张量复制，再针对热点尝试算子融合。整网编译有首次编译成本，本项目暂未测得整步收益。[FSDP 预取](https://docs.pytorch.org/tutorials/intermediate/FSDP_advanced_tutorial.html) · [PyTorch 算子融合指南](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html) · [离线时间线分析脚本](../../../exports/visual-steering-1202/ops/size_kineto_breakdown.py)
