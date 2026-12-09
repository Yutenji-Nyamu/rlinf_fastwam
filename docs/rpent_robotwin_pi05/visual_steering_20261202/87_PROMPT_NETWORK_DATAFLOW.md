# 双端软提示：排序数据怎样通过 π0.5，以及 CSPD 蒸馏了什么

2026-12-09，按本项目保存的训练、推理源码核对。当前排序训练用官方 50 条原始示教；一组更新动作专家，其余组冻结模型、只更新两张软提示表。64 行两组借用 CSPD 的优化器配方，监督仍是机器人动作的流匹配。

## 用一个排序例子看完整输入

种子 100000 的固定指令是 `Organize large block, medium block, and small block in the center of the table by size, largest first.` 每次调用还输入当下的头部、左腕和右腕 RGB 图，以及双臂共 14 维的状态，每臂有 6 个关节和 1 个夹爪值。[当前冻结指令表](86_FIXED_EVALUATION_96.md)

训练时，从一条原始示教取时刻 k 的这份观测，以及 k 起未来 50 个专家动作；推理时，同样读当前观测，未来动作由网络生成。自然语言一直作为输入保留；软提示是训练好的浮点表，所有排序观测共用，由服务载入，不是 agent 每次生成的文字。

```text
头图、左腕图、右腕图 ── resize/pad 224、图像编码 ── 图像 tokens
任务文字＋当前 QPOS14 ── 原 mean/std、state 离散化 ── 文字/state tokens
                                                        │
图文端： [三图 tokens] [Pv：N×2048] [任务＋state tokens] ──┤
                                                        ├─ 分块联合注意力
动作端：              [Pa：N×1024] [50 个带噪动作 tokens] ┤
时间 t ── 正弦编码＋MLP ── 动作专家各层的 adaRMS 条件 ───┘
                              │
                    只取末尾 50 个输出 → 线性层 → 50×32 速度场
```

三图与 state 的预处理沿 Sidney 原配置：绝对 QPOS、原 mean/std，`adapt_to_pi=false`、`extra_delta_transform=false`。state 先归一化，按 256 格离散为数字串，放入 `Task: …, State: …;\nAction:`，然后分词；动作归一化后由 14 维补到内部 32 维。π0.5 的动作端没有另加连续 state token。

实码：[Sidney 配置](../../../exports/visual-steering-1202/training/upstream/rlinf/models/embodiment/openpi/dataconfig/__init__.py) L455–465；[模型输入变换](../../../exports/visual-steering-1202/training/upstream/openpi/training/config.py) L125–135；[训练归一化顺序](../../../exports/visual-steering-1202/training/upstream/openpi/training/data_loader.py) L187–203；[官方 state tokenizer](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/tokenizer.py#L19-L44)。

## “双端”具体插在哪里

两张表只插在网络入口，不是在每层各放一份。`Pv` 位于全部图像 token 之后、语言/state token 之前；`Pa` 位于 50 个动作 token 之前。它们随后随各自隐藏状态经过整条网络。N=64 时可训练参数数目为 `64×(2048+1024)=196,608`；64 是提示行数，动作仍有 50 步。

两端使用不同的投影、MLP 和隐藏宽度；每层各自投影出匹配的 Q/K/V 后，沿序列维拼接做注意力，再拆回各端。这不是先让图文模型生成一句计划、再交给动作模型，而是动作端逐层读取图文特征。

注意力的可见范围是：

| 查询来自哪里 | 能读到什么 |
|---|---|
| 图像、Pv、任务/state | 整个图文前缀，双向可见 |
| Pa、50 个动作 | 整个图文前缀，以及全部 Pa 和 50 个动作 |

实现把原来第一个动作的“新块”标志移到 Pa 第一行，因此 Pa 与动作属于同一块；图文前缀不读取动作。动作提示的隐藏状态会随当前带噪动作和 t 改变，表的参数本身保持固定。

实码：[size_prompts.py](../../../exports/visual-steering-1202/training/size_prompts.py) `_insert` L30、`_install` L64；[联合 Q/K/V 与两端输出](../../../exports/visual-steering-1202/training/upstream/openpi/models_pytorch/gemma_pytorch.py) L158–235；[注意力块规则](../../../exports/visual-steering-1202/training/upstream/openpi/models_pytorch/pi0_pytorch.py) L52–81。

## 训练更新什么，梯度怎样回来

当前 raw 排序组从官方 50 条轨迹采样窗口，保留原图、原任务句和原动作。令归一化并补维的专家动作是 A（50×32），采样高斯噪声 ε 与时间 t：

```text
x_t = t·ε + (1−t)·A
目标速度 u_t = ε−A
预测速度 v_t = π0.5(三图, 任务/state, Pv, Pa, x_t, t)
loss = mean((v_t−u_t)²)
```

一次训练前向只采一个 t，联合处理图文与动作；不用推理 KV 缓存，也不跑 10 次去噪。默认 SFT 对内部 50×32 元素取平均。损失从动作输出沿冻结动作专家回传到 Pa，并经注意力、冻结图文网络回传到 Pv；冻结参数仍参与传播计算。提示参数少，主要减少优化器与存档开销；训练速度仍取决于跨层前向、反向和激活重计算。

| 当前组 | 更新参数 | 同一份监督 |
|---|---|---|
| 动作专家 | Gemma action expert、动作输入/输出投影、时间 MLP；图文模型冻结 | 原始专家动作的流匹配 MSE |
| 双端提示 8/16/32/64 | 仅 Pv、Pa；其余模型冻结 | 同上 |

Pv 初始化为按原语言嵌入尺度缩放的空白符向量，Pa 用标准差 0.02 的高斯初始化。提示主参数保存 FP32，进入网络时转为当前 embedding 的 dtype；初始化与监督沿本项目原方案。

实码：[raw 数据选择](../../../exports/visual-steering-1202/training/size_pools.py) L25–36、L181–207；[更新范围](../../../exports/visual-steering-1202/training/size_worker.py) L71–88；[冻结和初始化](../../../exports/visual-steering-1202/training/size_prompts.py) L137–158；[流匹配前向](../../../exports/visual-steering-1202/training/upstream/openpi/models_pytorch/pi0_pytorch.py) L316–373；[SFT 平均](../../../exports/visual-steering-1202/training/upstream/rlinf/models/embodiment/openpi/openpi_action_model.py) L377–414。

## 推理：一次观测，一份 KV，10 次动作更新

1. `SizePolicy` 载入原 Sidney 模型及同一对提示。当前观测进入模型后，图文前缀（含 Pv、任务和 state）计算一次每层 KV。
2. 从 `50×32` 高斯噪声开始。在 10 个 ODE 步中，每一步重新拼接 `Pa + 当前 x_t`，动作端读取固定的前缀 KV，并用当前 t 预测速度，更新全部 50 个动作。
3. Pa 的输出位置被丢弃，只保留最后 50 个动作位置；反归一化、取实际 14 维，返回绝对 `50×14 QPOS`。机器人执行后取得新观测，下次调用重新算前缀 KV。

因此，Pv 的影响可缓存于本次调用的前缀 KV；Pa 随动作端每个去噪步重新计算。H50 是一次返回的动作长度，M10 是生成这整段动作的迭代次数。当前服务明确用 `mode='eval'`，RLinf 在此选择 `flow_ode`；配置中的训练探索噪声分支不会在这条调用中启用。

实码：[服务加载](../../../exports/visual-steering-1202/inference/size_policy_service.py) L9–30；[真实批处理入口](../../../exports/visual-steering-1202/inference/batched_pi05.py) L116–143；[RLinf 采样与 KV](../../../exports/visual-steering-1202/training/upstream/rlinf/models/embodiment/openpi/openpi_action_model.py) `sample_actions` L982、`_sample_actions_with_prefix_cache` L1019、`get_suffix_out` L1231、`_build_prefix_cache` L1287；[输入/输出变换](../../../exports/visual-steering-1202/training/upstream/rlinf/models/embodiment/openpi/__init__.py) L116–132。

## CSPD 作者做了哪一步

CSPD 先让各个 RL 语言专家生成回答，经 verifier 筛选，得到问题 x 与正确回答 y；冻结其共享的 pre-RL 学生，仅训练一张输入软提示 P。它把专家的行为压进提示，使用的是**回答序列蒸馏**：目标为回答 token 的长度归一化负对数似然，而非教师 logits 的 KL。[原文 §2.1、公式 1](https://arxiv.org/html/2611.27376v1#S2.SS1)

```text
训练：system 头 → [可选随机文本 F] [P] → 原 system 文本 → 用户问题 → 教师回答
                                                            只在回答处算 CE
推理：system 头 → [P数学][P代码]…     → 原 system 文本 → 用户问题 → 逐 token 生成
```

作者代码先查普通词的 embedding，再在 system 头后直接拼入连续提示；训练将提示、问题、system 等位置的标签设为忽略。主实验一半样本在 P 前加来自同域其他问题的 128–256 token 上下文 F，训练其对前缀变化的适应性；推理去掉 F，将独立训练的提示按顺序直接拼接。M2RL 的每张表为 256×2560。[作者训练封装](https://github.com/UCSB-AI/CSPD/blob/2fa3eac591edbeb0552b0af5e5c712d99d76a3f7/src/soft_prompt_distillation/training.py) · [布局/训练入口](https://github.com/UCSB-AI/CSPD/blob/2fa3eac591edbeb0552b0af5e5c712d99d76a3f7/experiments/m2rl/train_sp.py) · [拼接代码](https://github.com/UCSB-AI/CSPD/blob/2fa3eac591edbeb0552b0af5e5c712d99d76a3f7/experiments/m2rl/compose.py)

推理仍是原语言模型自回归生成。作者生成入口把软提示表示为虚拟输入 token，放在相同的 system 插入位置，并屏蔽它们成为输出 token；生成器处理前缀并继续逐 token 解码。[作者生成代码](https://github.com/UCSB-AI/CSPD/blob/2fa3eac591edbeb0552b0af5e5c712d99d76a3f7/experiments/m2rl/eval/generate.py)

## 对照到我们的排序任务

| 环节 | CSPD 作者主实验 | 本项目当前双端排序提示 |
|---|---|---|
| 教材 | RL 语言专家的验收通过回答 | RoboTwin 官方 50 条专家示教 |
| 插入点 | system 头后的单张语言 embedding 表 | 图像后/文字前的 Pv，动作前的 Pa |
| 学习目标 | 正确回答 token 的 CE | 专家动作速度场的 MSE |
| 生成方式 | 自回归文本解码 | 一次前缀 KV＋10 步 ODE → H50 动作 |
| 64 行新组采用之处 | AdamW / Muon 与余弦学习率配方 | 两表分别优化；沿用本项目初始化、动作监督和预算 |

在排序例子里，Pv 改变三图、任务和 state 如何形成动作条件；Pa 改变动作端怎样使用这些条件及当前带噪轨迹。它们通过专家动作误差一起学习，无需先给每行指定“大块”“左臂”等词义。当前训练也没有把另一份训练后的动作专家权重或输出作为教师；准确名称是**双端软提示行为克隆，64 行组采用 CSPD 优化配方**。

配方实码：[size_train.py](../../../exports/visual-steering-1202/training/size_train.py) L157–172、[双表 Muon](../../../exports/visual-steering-1202/training/size_prompt_optim.py)；作者依据：[CSPD 附录 A](https://arxiv.org/html/2611.27376v1#A1)。训练预算与队列另见 [82](82_SORTING_QUEUE_AND_CSPD.md)。
