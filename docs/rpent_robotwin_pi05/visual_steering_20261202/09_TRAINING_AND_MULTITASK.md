# 训练参数、语言标注与多任务接法

2026-12-03。按最新决定，**RoboTwin全部50任务，共用一份视觉＋细粒度语言增强数据，只做一次π0.5 SFT**；语言-only组取消。A2B100局用于已验收短测，正式目标覆盖50×50局。数据覆盖和可运行入口见[12](12_ROBOTWIN50_DATA_AND_LABELS.md)，正式配置见 [sidney_sft_base.yaml](../../../exports/visual-steering-1202/training/config/sidney_sft_base.yaml)。

## 1. 哪些是原配方，哪些是两卡设置

主来源是所用权重自己的 [Sidney train_config.json](https://huggingface.co/SidneyXie/pi05_robotwin/raw/main/train_config.json)。我们继承这套优化配方；GR00T 2提供抓放点与阶段指挥接口，HINT提供π0.5全模块适配与阶段语义的参照。

| 项目 | 当前值与含义 | 来源/性质 |
|---|---|---|
| 训练步数 | 50,000次optimizer更新 | Sidney `steps`；目前预算沿用原训练，不是论文针对100局定出的数值 |
| global batch | 16个“当前观测→未来H50动作”样本/更新，两卡合计 | 数值取Sidney `batch_size=16`；原公开配置未给GPU数/累积方式，两卡global口径由本项目明确 |
| microbatch | 正式每卡每次forward/backward放8个样本 | 1/2/4/8各完成4次真实更新后选定；原Sidney配置未规定我们的microbatch |
| 累积次数 | 1；`8×2卡×1=16`，每个micro batch后完成一次optimizer更新 | 实际 `FSDPSftWorker.__init__` L46–56、`run_training` L140–174；历史acceptance显式保留micro1/累积8 |
| 优化器 | AdamW，LR峰值2.5e-5，β=(.9,.95)，ε=1e-8，WD=.01，梯度裁剪1.0 | Sidney `optimizer` 与 `policy.optimizer_*` |
| LR日程 | 预热1,000；cosine到30,000时降至2.5e-6；之后保持最低LR到50k | Sidney `scheduler`；按[LeRobot实际公式](https://github.com/huggingface/lerobot/blob/main/src/lerobot/optim/schedulers.py#L119)接入，非另拼一个RLinf默认日程 |
| 更新范围 | 视觉编码器、语言/连接层、动作expert与投影联合更新；不用LoRA | Sidney `freeze_vision_encoder=false / train_expert_only=false / use_peft=false`；本任务已验收四类参数有真实更新 |
| FULL_SHARD | 两卡分摊参数、梯度和optimizer状态，计算时按需聚合 | 本机RLinf/FSDP部署选项；不是GR00T 2给我们的batch配置。功能语义见[PyTorch](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.ShardingStrategy) |
| 数值精度 | FP32主参数/优化器，BF16前向计算，梯度归约FP32；FM MSE入口转FP32 | 已验收的RLinf接入选择，精确修复见[08第10节](08_RECIPE_SOURCE_MATRIX.md#10-两卡-sft-的实际-dtype-适配)；没有新增loss |
| 图像增强 | 关闭随机增强；三相机输入224² | Sidney `image_transforms.enable=false / image_resolution`；标记作为头图像素进入模型 |
| gradient checkpointing | Sidney原配置为true；当前RLinf入口false，但实际Gemma expert训练forward内部启用自身检查点 | 本地实际 `gemma_pytorch.py` L131–142；短测沿用这条已验收行为 |
| 保存/seed/loader | 每5,000步保存；seed1000；每rank loader workers4 | 数值取Sidney；RLinf保存完整续训分片及full_weights，保留策略沿用已实现机制 |

**50k具体是多少数据？** 每次采16个动作窗口，50k共80万个窗口。50个现有canonical根合计549,787帧，约1.46遍；其中`pi0-aloha-clean50-v1`与`adjust_bottle`已通过episode0的139帧state和next-action精确匹配。旧A2B100局14,800帧对应54遍，仅是短测数据尺度。一个样本含50步动作，不把帧数再独立乘50；实际供数沿原loader。

H50是每个训练目标的动作长度；14是物理动作维数，按原接口padding到32。`num_steps=10`是推理去噪步数；SFT直接调用原OpenPI flow-matching forward采噪声/时间并算MSE，不在每个训练样本里执行10轮完整rollout。源码为 `openpi_action_model.py` L377–414 → `pi0_pytorch.py` L316–373。

**microbatch已选8。** 固定global16，每卡micro1/2/4/8对应累积8/4/2/1，已各完成4次真实更新；排除首步后分别为 **4.673 / 2.084 / 1.130 / 0.6403秒每次更新**。micro8约24.99样本/秒，两rank allocated峰值约38.06GiB、reserved分别66.62/65.85GiB。计时覆盖全部累积与optimizer更新，前后均CUDA同步；micro1/2/4的实际loader batch和全部forward次数也已交叉核对。正式base已设micro8/global16/累积1，历史acceptance显式保留micro1。完整口径见[13运行审计](13_OPERATION_AND_RECOVERY.md)，可运行入口与全部实测表见[独立短测](../../../exports/visual-steering-1202/training/MICROBATCH_BENCHMARK.md)，正式50k日程保持原配方。

HINT的π0.5是另一套完整配方：batch32、LR2e-5→2e-7、warmup5k、sort50k/spell与peg80k；源码`fsdp_devices=2`且不冻结参数。这里取它“用同式视觉接口更新π0.5”的方法依据，优化参数继续用Sidney整套。[HINT Supp.I.1/Table S1](https://arxiv.org/html/2609.02653v3#Sx1.SS1) · [训练配置L388–553](https://github.com/robot-hint/HINT/blob/main/policy/pi/src/openpi/training/config.py#L388)

## 2. 当前文字标到了什么程度

**旧A2B100只有原整任务文字；新joint-v3已同时加入当前子指令和视觉提示。** 两条实样已构建：A2B153帧/3段，stack2 311帧/2段；实际OpenPI loader已读取三张224图、32维padding状态及H50动作。`Task goal`保留原目标，`Current instruction`写本段具体动作、对象、动作臂与关系。看[真实图与文本](11_INPUT_OUTPUT_EXAMPLES.md)。全50的真实标注与合并入口见[12](12_ROBOTWIN50_DATA_AND_LABELS.md)。

GR00T 2 G.2 p103明确：已有子任务标签就用子任务，没有则用整任务；p104的YAM逐步指令包含动作臂。因A2B本身是一轮抓放，整任务能覆盖这一轮动作；多轮抓放任务需要真正切出“当前哪一件、放到哪里”。[G.2 pp103–104](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=103)

HINT粒度更细：人工根据同步多视角视频及本体/力矩证据标交互阶段边界；Task Manager在阶段变化时给出当前指令与目标，抓取阶段关注物体，搬运/接触阶段关注目的地。其训练视觉接口由真值阶段/目标离线生成；这些标注步骤不能用“已有整任务prompt”代称。[Supp.I.1、II.1–2、III.1](https://arxiv.org/html/2609.02653v3)

**已实现的标注/合并入口按语义子任务组织，并要求在线agent使用同一种目标＋当前指令格式。**

1. 从原专家任务程序读取对象、目的地、动作臂及步骤顺序。抓放任务以实录事件对齐；按压、旋转、开门和双臂协作通过专家源码＋关键帧/视频标注真实边界，不能只靠夹爪事件。
2. 每个帧段增加 `subtask_id / instruction / arm / grasp_frame / release_frame`；指令写出“哪只臂，把什么放到哪里”。把该句写入逐帧`task_index`，动作标签与state保持原值。
3. 同一步内保留该子指令。全50任务用当前子任务的TCP路径；抓放点为有相应事件时的可选补充。抓放型步骤沿用inclusive release_frame边界，其他步骤使用实际标注边界。

具体例子：`stack_blocks_three`原专家依次调用红、绿、蓝三个 `pick_and_place_block`；`info`保存三物体及各自实际动作臂。可以据此标“用实际动作臂把红块放到堆叠起点”→“把绿块放到红块上”→“把蓝块放到绿块上”，而不是整段一直说“堆三个方块”。英文句式可沿用G.2 `use the <arm> arm to ...`；具体对象/关系由该任务源码给出。[固定版本任务源码L57–108](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/envs/stack_blocks_three.py#L57)

“靠近／合爪／抬升／运输／放下”是读轨迹的动作阶段；若要每阶段分别换语言，应另按HINT的边界/目标标注方法做。当前优先实现上述可直接对应任务程序的语义子任务标签；不把四个说明性阶段名宣称为已训练的细粒度指令。

## 3. 50任务统一复用现有示教

已逐个读取固定版本的50个专家任务源码，并与50个canonical根和50个官方原始包建立[覆盖清单](ROBOTWIN50_COVERAGE.json)。`total_tasks`是LeRobot中不同文字条目数，不是机器人任务种类数。范围包括抓放/堆叠、双臂共持/交接、开门/开盖、按压/转动、工具接触、摇晃/倾倒；具体表示和语言标注方式见[12](12_ROBOTWIN50_DATA_AND_LABELS.md)。

**复用全部2,500局成功动作，补几何与语言标签。** 50个固定版本原始ZIP共22.15GiB；现已有A2B两包，剩余48包21.58GiB。恢复HDF5用于相机标定、TCP和夹爪记录，无需重新仿真采这批动作。全任务采用同一个π0.5、同一QPOS14/H50及Sidney原norm；最终一个LeRobot根为`/data2/chenyiteng/visual-steering-20261203/robotwin50/joint`。

新增子指令按episode、帧段增量并入同一annotation目录，build写入同一dataset的逐帧`task_index`；原文字留在`original_instruction` sidecar。A2B＋stack2各一条只是检查数据转换的联合样例，完整目标仍是全部50任务。无夹爪事件的任务保留TCP路径并进入真实关键帧标注，不遗漏。

**需要新采的是新增行为与恢复状态。** 例如更换原任务未覆盖的对象/顺序，或从π0.5真实抓空、错放后的状态完成恢复：先执行教师程序得到成功续段，再记录观察、实际执行动作、子指令及标记，回灌同一视觉＋语言SFT。恢复采集另见[06](06_RECOVERY_SOURCES.md)，不把当前100局成功示教说成已有恢复数据。

## 4. 多任务评价需要改哪里

继续只训练一个模型，评价同一模型在50任务上的表现。推理入口把单个`task_name/seed`扩成50任务清单；同一权重逐任务重置RoboTwin，沿同一RPent工具和agent配置执行，保存每个任务自己的原生成功结果及子任务日志。

报告每项成功数/总局数和50任务等权平均，同时从日志看选对对象、选对位置、完成到第几个子任务。训练前后共用评价任务、场景seed和动作预算，不增加语言单独训练组。任务总成功沿RoboTwin原判定；子任务完成查看原专家阶段关系和执行图像。

数据侧合并episode编号、全局frame索引和文字`task_index`，保留每条样本的任务/子任务来源；相机、14维动作和统计继续沿Sidney合同。沿原loader按帧采样；只有全部50×50局及真实语言标签齐全，builder才生成正式`BUILD_COMPLETE.json`供队列使用。样例仅生成`SAMPLE_COMPLETE.json`；正式队列状态由根窗口维护。
