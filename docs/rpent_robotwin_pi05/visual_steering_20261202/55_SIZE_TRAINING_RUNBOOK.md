# 尺寸排序训练怎样运行和复现

先用原模型和调通的 harness 在相同的 96 个初景上评估。下面的训练入口接在这项评估后。GPU 短测单独保存。[实验索引](47_SIZE_RANKING_INDEX.md) · [训练验收数据](../../../exports/visual-steering-1202/public/size-training-acceptance-1207.json)

| 阶段 | 输入和更新 | 队列调用 |
|---|---|---|
| 普通单任务专家 | 官方 50 条原图、整任务文字、原动作。全参数 SFT。 | `size_train.py raw` |
| 普通指导专家 | 从选中的普通专家起步。原始、标记、纠正三池等权。全参数 SFT。 | `size_train.py guide --model-path <普通专家检查点>` |
| 排序软提示 | 原始 50 条。冻结多任务 π0.5，仅训练选定长度的两张排序表。 | `size_train.py prompt-task --length 16` |
| 指导软提示 | 冻结多任务 π0.5及选中的排序表。三池等权，更新新的指导表。 | `size_train.py prompt-guide --length 16 --task-prompt <排序提示检查点>` |

所有入口均接受 `--output <目录>`、`--steps`、`--save-every`。普通专家用 `raw --steps 5000 --save-every 500 --extend-raw` 在同一目录从完整第 2,000 步恢复优化器和采样位置，按 500 步均值最低的存档做 96 局正式对照。指导全参、双端 8／16／32 行的排序与指导提示也各训练 5,000 步。全参每 500 步存，软提示每 100 步存。逐步 loss 写入 `fit-curve.json`，各次训练用存档前 500 步的平均 loss 选权重并写入 `selected-by-loss.json`。三种提示长度再用同一组开发初景各比较一次。[普通专家设置](58_RAW_LOSS_AND_BASE_FEEDBACK.md) · [软提示依据](50_SIZE_SOFT_PROMPTS.md)

## 数据实际进来了多少

| 池 | 可用场景与阶段 | 有效起始帧 |
|---|---|---:|
| 原始 R | 官方 50 条 | 23,170 |
| 正常标记 M | 同 50 条，加 11 条已复核的自然成功 | 28,620 |
| 纠正 C | 100057 和 100062，两次原生成功的真实恢复 | 1,834 |

100062 虽然有 1,454 帧，但恢复从 479 帧开始，随后仍有空等。真正监督从 767 帧的重抓开始，到 1,448 帧结束。另一条 100057 从 319 帧到 1,470 帧。三池每 96 个窗口各取 32 个，每池先等概率抽场景，再从有效起点中均匀抽。窗末越过指令边界时，动作补齐到 H50 并屏蔽越界位置的损失。相同官方轨迹在 R、M 有两种输入，原动作保留。[采样器](../../../exports/visual-steering-1202/training/size_pools.py) · [数据取舍](51_SIZE_DATA_POOL.md)

下一轮用当前模型在新的恢复开发场景执行，由教师从首次可纠正的状态接入官方特权动作。原生成功并完成标注的纠正段进入 `dev-recovery/pool.json`。已用完整标注管线保存的其他恢复批也可用 `--extra-review <该批目录>` 增入。训练开始时将本轮所有场景、帧范围及所在根目录写成带哈希的数据清单。断点继续沿用旧清单，新一轮使用新输出目录。原始失败与设施故障留在执行档案。

官方数据用[原有标注构建器](../../../exports/visual-steering-1202/data/robotwin50_pipeline.py)的 `build` 模式，从已核过的阶段、目标和官方动作重画标记图。自然成功及真实恢复先用[自然轨迹转换器](../../../exports/visual-steering-1202/data/prepare_collected_successes.py)对齐执行前的三台相机、14 维状态与实际动作，再复用同一构建器。本次 11 条已审成功由[批量入口](../../../exports/visual-steering-1202/training/prepare_size_collected.py)直接读取已有标签重建。教师段的起点来自每步记录的 `prefix_replay → teacher` 转换，随后才按细指令剔除空等和完成阶段。

## 资源与产物

- 双卡 FSDP，每卡 16 个窗口，全局 B32。执行动作是 14 维绝对关节与夹爪目标，三台相机；OpenPI 内部填充到 32 维，预测 H50。全参数 AdamW 峰值学习率 2.5e-5，1,000 步预热，FP32 累积并以 BF16 计算，沿用项目已验收的 Sidney 配方。
- 软提示学习率 0.2，50 步预热后余弦衰减到 0.02，权重衰减 0。每端 8、16、32 行分别是 24,576、49,152、98,304 个可训练参数。实际动作专家输入、注意力掩码、训练和推理共用[提示实现](../../../exports/visual-steering-1202/training/size_prompts.py)。
- 全参数训练保存完整推理权重和两个 rank 的恢复状态。提示训练保存小型 `size_prompt.pt` 和两卡优化器状态。每个可部署检查点都有 `size_policy.json`，声明使用哪个原始 Sidney 模型、转换信息和归一化。评测只传 `--model-path <检查点目录>`。
- 深圳 1 机的数据和权重在 `/data2/chenyiteng/results/size-ranking-1207`。复现原始两步验收用 `size_train.py raw --steps 2 --save-every 2 --output <独立目录>`，重新加载用 `check_size_policy.py <检查点目录> --card 6 --output <回执.json>`。[训练入口](../../../exports/visual-steering-1202/training/size_train.py) · [线上推理验收](../../../exports/visual-steering-1202/training/check_size_policy.py)

## 已实际测到什么

两卡全参数短测的动作损失依次为 0.0239、0.0161。第二阶段按同一 checkpoint 加载，813 个状态张量逐元素一致，三池读取后在纠正样本上的动作损失为 0.105。在线评估用的 SizePolicy 也已读回这份权重，真实官方首帧输入得到 50×14 个有限动作。任务成功率由闭环另测。

8、16、32 行的排序提示已分别用真实 π0.5 和官方样本反向更新一次。16 行指导提示用真实恢复动作训练时，两张新表均有非零梯度，冻结排序表逐元素保留。两进程 CPU FSDP 对上述四种配置各做存盘、清空、续载和部署读取，合计十张表全部精确一致。再将四个存档分别装入同一个真实 π0.5，使用同一条官方三相机观测，各自完成 M10 推理并输出 50×14 个有限动作。[完整数值回执](../../../exports/visual-steering-1202/public/size-training-acceptance-1207.json)
