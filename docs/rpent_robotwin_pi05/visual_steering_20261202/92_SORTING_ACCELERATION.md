# 排列积木训练加速索引

当前全局 B32，每张 H100 处理 16 个动作窗口。一次更新依次读取训练窗口、编码相机图像、运行图文和动作 Transformer、计算动作损失、反向传播、更新参数。动作专家的原生短测分别用约 276 ms 前向、505 ms 反向、21 ms 更新；实训每 500 步另有一次大存档。[时间线与统计口径](88_SORTING_OPTIMIZATION_EVIDENCE.md)

| 位置 | 本项目采用的做法 | 证据 |
|---|---|---|
| 视觉编码 | 官方 50 条 clean 示教反复入训。关闭图像增强且视觉塔和投影器固定时，三相机的同一帧特征可复用 | [原生双卡对照](90_FROZEN_VISUAL_CACHE.md) |
| 联合 Transformer 反向 | 视提示长度保留部分前向激活。32 行保留 12 层，256 行保留 6 层。两者均使用真实 B32 做过显存和速度对照 | [分档实验](85_SORTING_MEMORY_AND_STORAGE.md) |
| 存档 | 动作专家的最新及最低 500 步平均损失优先占快盘，老档完成慢盘归档后释放快盘。预留空间不足时允许完整断点直接写入慢盘。软提示只存提示、优化器及恢复状态 | [存档实测](83_SORTING_SPEED_AND_SAVING.md) · [两级存档实现](../../../exports/visual-steering-1202/training/size_tiered_checkpoint.py) |

本次整理了动作专家的两个历史断点。38,500 步慢盘已经有完整恢复档，核准目录清单、字节数及写完标识后释放快盘重复副本。37,000 步完整迁至慢盘，原恢复入口可继续解析到该档。两项合计释放 102.95 GiB，随后新档又占用了部分空间。保存时现已为快盘预留 128 GiB，快盘和 home 的后续整理方法见[共享服务器的磁盘余量](85_SORTING_MEMORY_AND_STORAGE.md#共享服务器的磁盘余量)。

## 一台机器只算一次冻结视觉特征

50 条官方示教共 23,170 帧，每帧三张相机图。用真实训练的两卡 B32 入口跑完整批次，各卡以原生的 16 个窗口计算。共享主存保存 69,510 份原始 BF16 特征，占 67.9 GiB。一个作业写完后，其他作业按帧号和相机读取，继续计算当前的任务提示、关节状态、动作噪声、损失和梯度。[共享主存实现](../../../exports/visual-steering-1202/training/size_shared_vision.py) · [跨进程验证](../../../exports/visual-steering-1202/training/size_shared_vision_trial.py)

缓存使用固定示教的路径、文件大小与修改时间、预处理代码、模型配置、视觉编码器和投影器的实际权重摘要，以及精度和每卡批量来识别。动作专家或软提示的参数更新均发生在视觉特征之后。进程中途退出时，仅已写完并置为就绪的特征可供读取。首次建库遇到数据加载子进程不能序列化局部类，改用模块级顺序采样类，重新完成了全部 23,170 帧。[训练数据入口](../../../exports/visual-steering-1202/training/size_pools.py)

首次顺序计算和写入用时 294.6 秒。随后分别启动动作专家和 32 行软提示的新进程。两者均从首批完整读取同一份特征，写入特征数为零。对固定的像素、动作、噪声和时间做两次连续优化器更新，逐步对比三相机特征、损失、全部可训练梯度、更新后参数和随机状态，两组均逐值一致。

| 双 H100，总 B32 | 原生窗口/秒 | 跨作业缓存窗口/秒 | 吞吐变化 | 两步逐值核对的可训练元素 |
|---|---:|---:|---:|---:|
| 动作专家，42k 存档 | 39.62 | 46.28 | +16.8% | 693,422,112 |
| 32 行提示，30k 存档 | 42.24 | 49.31 | +16.7% | 98,304 |

两卡短测包含从主存取特征到 GPU 的时间。端到端训练还包括加载、存档和首次建库。正式动作专家从 42k 续训的前 500 个批次在两卡均为 500/500 命中，均写入零个新特征，42,500 步完整断点已提交。同一份共享库已接入动作专家、32 行、256 行和两组 64 行作业。后面三组的实际吞吐单独记账。[独立对照与正式作业读数](../../../exports/visual-steering-1202/public/size-sorting-bare-shared-dec09.json) · [启用代码](../../../exports/visual-steering-1202/training/size_vision_experiment.py)

## 三种进一步优化分别省在哪里

**旋转位置编码（RoPE）。** 每层为各 token 生成新的查询 Q 与键 K。RoPE 用 token 的位置和维度频率选择旋转角，把旋转分别应用于 Q、K。OpenPI 的 18 个联合层沿用同一组位置、同一个 rotary 模块，每层都生成角度的 cos/sin 表。一次更新可在相同设备、位置、频率、精度下复用这张表，每层仍用自己的 Q、K 做旋转。标准 Transformers Gemma 已在进入层循环前计算位置嵌入。[本项目所用 OpenPI 函数](../../../exports/visual-steering-1202/training/upstream/openpi/models_pytorch/gemma_pytorch.py) · [Transformers Gemma](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma/modeling_gemma.py)

**注意力融合。** 每个联合层先算查询与键的相关性，按掩码归一化，再对 V 加权。原生 eager 会产生整张 token×token 分数表。融合内核分块做归一化和加权，减少显存往返。分组头数、前缀／动作掩码、填充位置和缩放都必须保留。BF16 的归约顺序会影响舍入，整步收益与数值误差需要各自测量。[PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) · [FlashAttention](https://arxiv.org/abs/2205.14135)

**冻结图文前缀的 K/V。** 训练动作专家时，图像、文字、状态和对应编码器固定。同一输入再次出现，各层提供给动作端的前缀 K/V 可重用。训练软提示时，图文提示在每次更新后变化，后续各层的前缀 K/V 和传回提示的梯度也会变化。两种训练共同能复用的是进入提示之前的视觉特征。训练每窗口抽一次噪声和时间；π0.5 推理已复用单次观测的前缀，供多轮动作去噪读取。[训练与推理两个入口](../../../exports/visual-steering-1202/training/upstream/openpi/models_pytorch/pi0_pytorch.py) · [图文和动作提示的位置](87_PROMPT_NETWORK_DATAFLOW.md)

当前动作专家实测有 18 层、单头 K/V、每头 256 维；示例的 1,018 个位置包含 968 个图文前缀位置和 50 个动作位置。若用 BF16 为 23,170 帧保存完整稠密前缀，两张表合计约 385 GiB。主存还须在每次训练读取中向 GPU 传输约 17 MiB/帧，方案应独立测含传输的整步收益。

## 用真实训练输入核对计算变化

从 42k 动作专家原生前向捕获一个样本，序列长 1,018，8 个查询头、1 个共享 K/V 头。18 层的位置角度表逐值相同；将实际 Q、K 用首层和末层的角度表各旋转一次，旋转结果与输入梯度的最大绝对差均为零。复用角度表的整步加速仍待测量。

同一层使用原生双塔掩码，在 891 个有效查询位置计算输出相对 L2 差。PyTorch 默认 SDPA 选择 cuDNN 后端，相对当前实现相差 18.81%；强制 MATH 后端相差 0.247%。默认后端的输入梯度也发生变化。当前训练继续使用原生注意力。这些数值对应单层真实输入，整网损失和闭环成功率另有各自的测量口径。[实测算子](../../../exports/visual-steering-1202/training/size_attention_audit.py) · [输出、梯度与后端回执](../../../exports/visual-steering-1202/public/size-sorting-bare-shared-dec09.json)
