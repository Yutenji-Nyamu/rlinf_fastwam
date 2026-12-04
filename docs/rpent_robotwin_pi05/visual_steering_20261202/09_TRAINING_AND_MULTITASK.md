# Batch、两卡训练与完整配方

2026-12-03。当前只做**一份视觉＋细语言增强数据、一次全参数 π0.5 SFT**。batch 的数值、硬件并行方式、训练预算是三个不同决定。本文拆开讲清；图和真实样本见[11](11_INPUT_OUTPUT_EXAMPLES.md)。

## 1. Batch 到底数什么

一次 optimizer update 前，模型看若干训练样本，把它们的梯度平均后更新一次参数。**global batch 就是这次更新合计用了多少个样本。** 本项目一个样本是“当前三相机图像＋状态＋文字 → 未来 H50 动作块”。batch16 是16个这样的窗口，不是16局、16任务、16个仿真环境，也不是16个单步动作。

```text
global batch B = 数据并行份数 D × 每卡 microbatch m × 梯度累积次数 A
当前：32 = 2 × 16 × 1
旧验收：16 = 2 × 1 × 8
```

当前m=16：每卡一次处理16个窗口，两卡共32个，再更新一次。历史B16短测的m=1/A=8与m=8/A=1，有效batch相同；前者串行累积8次，后者一次完成。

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

**B变了，要一起看学习率、更新次数和数据采样。** 大batch经常配更大的LR及warmup；经典线性LR缩放来自特定SGD训练条件，不能直接套到我们的AdamW。Adam/RMSprop的平方根缩放同样有适用假设。早期固定B16只优化m/A；本轮进一步做B16/32/64、必要时128的四步吞吐短测，再据结果选择正式执行配置。[Goyal等，SGD与warmup](https://arxiv.org/abs/1706.02677) · [Malladi等，adaptive optimizer scaling](https://arxiv.org/abs/2205.10287)

现有50任务共549,787个观测帧。50k×16=800,000个采样窗口，约1.46遍帧级数据；50k×32约2.91遍。窗口重叠、采样/末端padding按原loader执行，这不是独立完成1.46次全部机器人任务。若改B而想保持总供数，应同时重算步数、warmup与保存间隔；不能只比较相同“50k”的结果。

**50个任务不要求batch≥50。** 一个batch可以只含其中部分任务，多个更新累积覆盖50任务。当前沿原loader按帧采样，长轨迹贡献更多样本；任务均衡属于采样权重设置，和batch本身是两回事。多任务评价则逐任务报告成功率，并给50任务等权均值。

## 3. 其他模型怎么设：看训练阶段和口径

### 先看最贴近我们的RoboTwin 50任务联合训练

12月3日重新核对作者模型卡、训练JSON/YAML和代码说明。以下优先选择**同一个模型联合训练50任务**的记录。

| 直接参考 | 50任务数据 | batch、更新与模型合同 | 对我们最有用的部分 |
|---|---|---|---|
| **Sidney π0.5，当前初始化** | `robotwin_unified`，27,500局/6,075,103帧 | 配置batch16、最终50k步；H50、absolute QPOS14、三图224、LR2.5e-5 | 继续沿用当前权重、动作合同和优化器；作者JSON没有卡数/累积信息，原global16是部署起点，现按用户选择改为32。[模型卡](https://huggingface.co/SidneyXie/pi05_robotwin/blob/main/README.md) · [配置](https://huggingface.co/SidneyXie/pi05_robotwin/blob/main/train_config.json) |
| **Motus发布的π0.5 RoboTwin2** | 明确50任务joint，每任务50 clean＋500 randomized＝27,500局 | 配置batch128、步数上限1,000,000；H32、delta joint；GPU数/累积和最终训练步数未在卡中给出 | 同一π0.5可用更大batch做全50联合；按任务汇合数据、每局随机选原指令变体可参考。动作表示和H不同，保留我们的已验收合同。[作者配方](https://huggingface.co/motus-robotics/pi0.5_robotwin2/blob/main/README.md) |
| **StarVLA / Qwen3-VL-OFT** | 明确有50×50 clean的单模型版本；另有50×550 joint版本 | All版checkpoint配置：每卡4、累积1、150k、VLM LR1e-5/action1e-4、H50、abs14；该YAML未给设备数，因此不推算global | **2500局clean联合训练50任务有直接先例**；任务列表、逐任务同模型评估可直接参考。每卡4不是global4。[官方50任务说明](https://github.com/starVLA/starVLA/blob/starVLA_dev/examples/simBenchmarks/Robotwin/README.md) · [All版实际配置](https://huggingface.co/StarVLA/Qwen3-VL-OFT-RoboTwin2-All/blob/main/config.yaml) |
| **TurboVLA RoboTwin all50** | 50任务等权；任务内clean:randomized＝1:10 | 8卡×每卡64×累积1＝global512，150k，LR5e-5；三图224、H50、abs14；冻结BERT、训练DINOv3/交互层/ACT | 提供明确的任务均衡采样实现与完整batch口径；模型结构不同，数值用于解释采样/规模，不替换π0.5优化器。[训练说明](https://github.com/H-EmbodVis/TurboVLA/blob/main/experiments/robotwin/README.md) · [all50配置](https://github.com/H-EmbodVis/TurboVLA/blob/main/experiments/robotwin/configs/taskbalanced_all50.yaml) |

**本项目选择：Sidney继续做模型/动作/优化主干；StarVLA的50×50单模型设置作为当前数据规模的直接参照；Motus用于比较π0.5的联合数据与batch范围；TurboVLA用于看清任务采样。** 我们现在是给已有多任务权重加视觉/细语言能力，新增数据2500局；原权重的27,500局预训练数据与本次新增数据分开计数。采用较大batch要依据本机吞吐测量，再一起写清更新次数与供数预算。

### 其他阶段的通用参照

下表是具体论文/仓库配方，不把一个数当成该模型所有任务的固定值。预训练通常数据更大、设备更多；小数据适配的batch常更小。

| 模型与具体配置 | batch及并行口径 | 原始依据 |
|---|---|---|
| 所用Sidney π0.5 RoboTwin | 配置batch_size=16、50k步；公开JSON未给启动卡数/累积方式。原部署global16；现正式配置32 | [权重作者配置](https://huggingface.co/SidneyXie/pi05_robotwin/raw/main/train_config.json) |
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

这轮历史B16短测选**每卡8、累积1**，约24.99窗口/秒。micro8时每rank峰值allocated约38.06GiB，reserved约66.62/65.85GiB，卡容量80GB。allocated是张量实际占用，reserved还包含PyTorch缓存池；nvidia-smi还会包含CUDA等开销，三者口径不同。

FULL_SHARD在两卡分摊参数、梯度、Adam状态；计算时仍要聚合部分参数，激活、临时缓冲和输入随m变化。**在B16、D2、整数A≥1这个条件下，m8已经是最大microbatch**；更大的m要配更大的global B。[原micro测量](../../../exports/visual-steering-1202/training/MICROBATCH_BENCHMARK.md)

**12月3日晚进一步实测global B：B32最快。** 三项仍是同一模型、数据和原优化器，每项4次更新、去掉第1次计时，无保存。

| global / 每卡micro / 累积 | 秒/更新 | 窗口/秒 | 每卡张量峰值 | 每卡整卡占用峰值 | GPU活跃率5/6 |
|---|---:|---:|---:|---:|---|
| 16 / 8 / 1 | 0.708 | 22.60 | 38.06GiB | 67.9GiB | 74.5% / 80.7% |
| **32 / 16 / 1** | **1.029** | **31.11** | **46.35GiB** | **68.8GiB** | **90.6% / 91.2%** |
| 64 / 32 / 1 | 2.191 | 29.21 | 62.98GiB | 78.2–79.0GiB | 85.4% / 80.2% |

B32比同次B16快37.6%；B64占用更多显存，吞吐下降，按预设收益条件停止，没有继续B128。用户已确认**global32＝每卡16×2×累积1**，配置已应用；50k更新、原LR日程保持，即160万个窗口。batch增大后总供数随之增加，不把这次吞吐选择描述成已经验证训练效果。[完整实测、缓存口径及启动回执](../../../exports/visual-steering-1202/training/GLOBAL_BATCH_BENCHMARK.md)

## 5. 本次SFT究竟训练什么

沿原OpenPI flow-matching：对专家未来H50动作加噪；模型结合图、state、文字预测去噪速度，按原MSE更新。更新视觉编码器、语言/连接层与action expert全部参数；不用LoRA，agent不反传。M10是推理去噪步数，不是每个训练样本都跑10次环境或10轮完整采样。

| 参数 | 当前实际设置 | 依据 |
|---|---|---|
| 初始化/动作合同 | Sidney多任务π0.5；三相机224²、QPOS14、H50、内部padding32、原mean/std | 当前已跑通权重与原OpenPI数据入口 |
| 预算/供数 | 50k更新、global32、micro16×2卡×累积1；seed1000、每rank workers4 | 50k/seed/workers沿Sidney；B32由用户接受，micro来自本机实测 |
| AdamW | 峰值LR2.5e-5，β(.9,.95)，eps1e-8，weight decay.01，clip1 | Sidney优化配置 |
| LR日程 | warmup1000；cosine到30k时为2.5e-6，之后到50k保持最低值 | Sidney，按[LeRobot实际日程公式](https://github.com/huggingface/lerobot/blob/main/src/lerobot/optim/schedulers.py)接入 |
| 分片/精度 | FULL_SHARD；FP32主参数和优化器、BF16计算、FP32梯度归约/FM MSE入口 | RLinf部署适配，已通过真实更新/存盘/重载 |
| 图像增强/检查点 | 随机图像增强关闭；RLinf显式gradient checkpointing false，Gemma expert训练forward内部仍用自身checkpoint | 前者Sidney；后者当前实际代码行为 |
| 保存 | 每5000步；完整续训分片及full weights | 原RLinf SFT runner；历史2步更新后813 tensors精确重载通过 |

实现与配置：[sidney_sft_base.yaml](../../../exports/visual-steering-1202/training/config/sidney_sft_base.yaml)、[训练入口](../../../exports/visual-steering-1202/training/README.md)、[dtype适配依据](08_RECIPE_SOURCE_MATRIX.md#10-两卡-sft-的实际-dtype-适配)。

## 6. 数据与执行顺序

原成功动作复用，新增阶段语言和GR00T2式抓放点合在同一帧；不再建语言单独组。训练字符串统一 `Task goal: ...\nCurrent instruction: ...`。正式50任务所需2500局已完成原包/对齐/关键帧准备；四路Codex标注已在CPU后台运行。按铃/开盖使用同式操作点；自然成功和成功恢复走同一标注入口。[数据进度](12_ROBOTWIN50_DATA_AND_LABELS.md)

12月4日最新顺序：**在线短测优先 → 全50×64自然采集/恢复与数据合并 → 一次视觉＋语言SFT（B32）及逐任务评价 → 从原始Dojo权重开始FP32＋终点1/0 GRPO → 原EXPO → RLT**。共享批量策略服务已实测，当前每卡8环境；详见[16](16_PARALLEL_COLLECTION.md)。正式SFT同时等待完整joint数据；随后沿同一agent、任务seed和动作预算评价训练前后，逐任务汇报50任务结果。
