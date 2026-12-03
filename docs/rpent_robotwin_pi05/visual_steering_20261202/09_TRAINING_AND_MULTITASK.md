# Batch、两卡训练与完整配方

2026-12-03。当前只做**一份视觉＋细语言增强数据、一次全参数 π0.5 SFT**。batch 的数值、硬件并行方式、训练预算是三个不同决定。本文拆开讲清；图和真实样本见[11](11_INPUT_OUTPUT_EXAMPLES.md)。

## 1. Batch 到底数什么

一次 optimizer update 前，模型看若干训练样本，把它们的梯度平均后更新一次参数。**global batch 就是这次更新合计用了多少个样本。** 本项目一个样本是“当前三相机图像＋状态＋文字 → 未来 H50 动作块”。batch16 是16个这样的窗口，不是16局、16任务、16个仿真环境，也不是16个单步动作。

```text
global batch B = 数据并行份数 D × 每卡 microbatch m × 梯度累积次数 A
当前：16 = 2 × 8 × 1
旧验收：16 = 2 × 1 × 8
```

m=8：每张卡一次前向/反向同时处理8个窗口；两卡读不同样本，总共16个，随后更新一次。m=1、A=8：两卡每次各处理1个，先后累积8次梯度再更新；中间不改模型参数。正确缩放 loss 后，两种设置的有效 batch 相同，随机数和浮点运算顺序可能不同。

**batch 不是 GPU 数。** D 是数据并行份数；tensor/pipeline parallel 把同一个样本的模型计算分给多卡，不直接把样本数乘上总卡数。本项目两张 FSDP rank 各读不同样本，所以 D=2。[PyTorch FSDP](https://docs.pytorch.org/docs/stable/fsdp.html) · [Transformers 参数定义](https://huggingface.co/docs/transformers/main/en/main_classes/trainer)

## 2. 它分别影响什么

| 改哪个量 | 直接影响 | 本项目的直观例子 |
|---|---|---|
| global batch B | 一次梯度平均多少样本、梯度噪声；固定更新次数时也改变总供数 | B16、50k更新＝80万个窗口；B32、50k＝160万个 |
| microbatch m | 一次计算的激活显存、GPU并行利用、单次前反向时间 | m1→8需要更多激活显存，但减少累积与反复调度 |
| 累积 A | 同一次更新里做多少轮串行前反向；用时间换较低激活显存 | B16、D2下，m1/A8和m8/A1有效样本量相同 |
| 数据并行 D | 同时处理样本的设备数，同时引入通信 | 若m/A不变，2卡改4卡会把B翻倍 |
| 更新步数 S | optimizer和LR scheduler走多少次 | 固定80万窗口，B16要50k更新，B32只要25k |
| H50、图像分辨率/视角、文字长度 | 单样本的计算量与显存，进而限制可用m | H50是动作序列长度；不会让batch16变成800个独立样本 |

较大的B平均掉更多采样噪声；若样本独立，均值方差约随1/B下降。但同一轨迹相邻帧高度相关，16个相邻窗口的信息量不等于16个独立场景。超过任务/训练阶段对应的有效批量后，继续增大B的计算收益会下降。这不是“越大越准”或“越小越泛化”的固定规律。[McCandlish等，gradient noise scale](https://arxiv.org/abs/1812.06162)

**B变了，要一起看学习率、更新次数和数据采样。** 大batch经常配更大的LR及warmup；经典线性LR缩放来自特定SGD训练条件，不能直接套到我们的AdamW。Adam/RMSprop的平方根缩放同样有适用假设。因此这轮只调整m/A提高吞吐，保留B16和Sidney LR，未新增batch对比训练。[Goyal等，SGD与warmup](https://arxiv.org/abs/1706.02677) · [Malladi等，adaptive optimizer scaling](https://arxiv.org/abs/2205.10287)

现有50任务共549,787个观测帧。50k×16=800,000个采样窗口，约1.46遍帧级数据；50k×32约2.91遍。窗口重叠、采样/末端padding按原loader执行，这不是独立完成1.46次全部机器人任务。若改B而想保持总供数，应同时重算步数、warmup与保存间隔；不能只比较相同“50k”的结果。

**50个任务不要求batch≥50。** 一个batch可以只含其中部分任务，多个更新累积覆盖50任务。当前沿原loader按帧采样，长轨迹贡献更多样本；任务均衡属于采样权重设置，和batch本身是两回事。多任务评价则逐任务报告成功率，并给50任务等权均值。

## 3. 其他模型怎么设：看训练阶段和口径

下表是具体论文/仓库配方，不把一个数当成该模型所有任务的固定值。预训练通常数据更大、设备更多；小数据适配的batch常更小。

| 模型与具体配置 | batch及并行口径 | 原始依据 |
|---|---|---|
| 所用Sidney π0.5 RoboTwin | 配置batch_size=16、50k步；公开JSON未给启动卡数/累积方式。我们明确采用**global16** | [权重作者配置](https://huggingface.co/SidneyXie/pi05_robotwin/raw/main/train_config.json) |
| 官方OpenPI π0.5 | TrainConfig默认global32；pi05_droid_finetune 32、pi05_aloha_pen_uncap 64、pi05_libero 256、pi05_full_droid_finetune 256 | [官方训练配置](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py) |
| HINT π0.5 | pi05_piper_sort_HINT global32、fsdp_devices=2、50k步；LR2e-5，warmup5k | [作者配置](https://github.com/robot-hint/HINT/blob/main/policy/pi/src/openpi/training/config.py) |
| GR00T 2，G.2 agentic适配 | YAM global320/32张GB300；Dexter混合批448/64张GB300，平均YAM320＋Dexter128；20k步、AdamW5e-5 | [白皮书Table21，p104](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=104) |
| OpenVLA，OXE预训练 | global2048＝64卡×每卡32；Bridge配置global256＝8卡×32 | [作者预训练配置](https://github.com/openvla/openvla/blob/main/prismatic/conf/vla.py) |
| OpenVLA，LoRA微调示例 | 脚本batch16是**每进程DataLoader batch**；单卡、累积1示例才等于global16，README报告约72GB | [脚本](https://github.com/openvla/openvla/blob/main/vla-scripts/finetune.py) · [说明](https://github.com/openvla/openvla#fine-tuning-openvla-via-lora) |
| OpenVLA-OFT | LIBERO global64＝8卡×8；ALOHA OFT+ global32＝8卡×4 | [论文附录Tables IV–IX](https://arxiv.org/html/2502.19645v1) |
| Octo | 预训练global2048，TPUv4-128；官方微调配置global256、50k步 | [论文TableIV](https://arxiv.org/html/2405.12213v2) · [微调配置](https://github.com/octo-models/octo/blob/main/scripts/configs/finetune_config.py) · [global口径](https://github.com/octo-models/octo/blob/main/scripts/finetune.py) |
| Diffusion Policy，image UNet配置 | 单卡DataLoader64、累积1，即global64；H16、2帧观测、执行8步 | [作者原始配置](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/config/train_diffusion_unet_image_workspace.yaml) |

**B16是沿所用权重配方选的起点，既不是原π0.5统一默认，也不是已证明的最优batch。** GR00T2的数百batch对应其硬件、数据混合和训练方案，不能只抄这个数替换我们的优化配方。

## 4. 两张H100有没有用好：已完成的实际短测

固定global16、原模型/数据/优化器，测试m1/2/4/8；每种完成4次真实更新，去掉首步，取第2–4步两rank中较慢的平均更新时间。计时包含读数、全部累积、前反向、optimizer及通信，前后CUDA同步。

| 每卡micro m | 累积 A | global B | 秒/更新 |
|---:|---:|---:|---:|
| 1 | 8 | 16 | 4.673 |
| 2 | 4 | 16 | 2.084 |
| 4 | 2 | 16 | 1.130 |
| **8** | **1** | **16** | **0.6403** |

正式配置已选**每卡8、累积1**，约24.99窗口/秒。micro8时每rank峰值allocated约38.06GiB，reserved约66.62/65.85GiB，卡容量80GB。allocated是张量实际占用，reserved还包含PyTorch缓存池；nvidia-smi还会包含CUDA等开销，三者口径不同。

FULL_SHARD在两卡分摊参数、梯度、Adam状态；计算时仍要聚合部分参数，激活、临时缓冲和输入随m变化。显存用满不是目标，实际吞吐更有意义。**在B16、D2、整数A≥1这个条件下，m8已经是最大microbatch**；改m16至少会把B增至32，属于另一个训练配方决定。当前短测选好了该B下的执行方式，没有做全局B的效果搜索。[完整测量及回执](../../../exports/visual-steering-1202/training/MICROBATCH_BENCHMARK.md)

## 5. 本次SFT究竟训练什么

沿原OpenPI flow-matching：对专家未来H50动作加噪；模型结合图、state、文字预测去噪速度，按原MSE更新。更新视觉编码器、语言/连接层与action expert全部参数；不用LoRA，agent不反传。M10是推理去噪步数，不是每个训练样本都跑10次环境或10轮完整采样。

| 参数 | 当前实际设置 | 依据 |
|---|---|---|
| 初始化/动作合同 | Sidney多任务π0.5；三相机224²、QPOS14、H50、内部padding32、原mean/std | 当前已跑通权重与原OpenPI数据入口 |
| 预算/供数 | 50k更新、global16、micro8×2卡×累积1；seed1000、每rank workers4 | 数值沿Sidney；micro来自上表实测 |
| AdamW | 峰值LR2.5e-5，β(.9,.95)，eps1e-8，weight decay.01，clip1 | Sidney优化配置 |
| LR日程 | warmup1000；cosine到30k时为2.5e-6，之后到50k保持最低值 | Sidney，按[LeRobot实际日程公式](https://github.com/huggingface/lerobot/blob/main/src/lerobot/optim/schedulers.py)接入 |
| 分片/精度 | FULL_SHARD；FP32主参数和优化器、BF16计算、FP32梯度归约/FM MSE入口 | RLinf部署适配，已通过真实更新/存盘/重载 |
| 图像增强/检查点 | 随机图像增强关闭；RLinf显式gradient checkpointing false，Gemma expert训练forward内部仍用自身checkpoint | 前者Sidney；后者当前实际代码行为 |
| 保存 | 每5000步；完整续训分片及full weights | 原RLinf SFT runner；历史2步更新后813 tensors精确重载通过 |

实现与配置：[sidney_sft_base.yaml](../../../exports/visual-steering-1202/training/config/sidney_sft_base.yaml)、[训练入口](../../../exports/visual-steering-1202/training/README.md)、[dtype适配依据](08_RECIPE_SOURCE_MATRIX.md#10-两卡-sft-的实际-dtype-适配)。

## 6. 数据与执行顺序

原成功动作复用，新增阶段语言和GR00T2式抓放点合在同一帧；不再建语言单独组。训练字符串统一 `Task goal: ...\nCurrent instruction: ...`。目前正式50任务所需2500局已完成原包/对齐/关键帧准备，101局有阶段标签、2399局待真实语义标注；两条点式联合样例及一条恢复样例通过原loader。[数据进度](12_ROBOTWIN50_DATA_AND_LABELS.md)

队列仍为：**在线短测优先 → GRPO300 → 完整joint的一次视觉＋语言SFT → 原EXPO → RLT**。正式SFT同时等待完整joint数据；随后沿同一agent、任务seed和动作预算评价训练前后，逐任务汇报50任务结果。
