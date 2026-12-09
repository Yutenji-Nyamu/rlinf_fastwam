# 两张提示表从哪里开始：初始化、恢复与对照

## 本轮如何选图文端初值

当前保留空格嵌入。空格是模型认识的非零向量，每行独立学习，位置编码给各行不同位置。复制后的许多行会改变注意力分配，因此 256 行的初始效果值得在已排的闭环评测中观察。双端 π0.5 工作沿用了空格初始化，其直接比较初始化的实验证据来自视觉检测，其中空格在八个可区分的数据集里赢了五个。其机器人部分使用每端 16 行，没有比较 256 行的空格与随机抽词。[双端论文 §5.3 与 §7](https://arxiv.org/html/2609.11310v1)

CSPD 为每行独立、有放回地从所有允许的普通 token 编号里均匀抽一个，避开特殊 token，用抽中的**整行已有词嵌入**作为初值。M2RL 实验的初始化种子为 42。这样初始各行有多样性，抽到的内容和任务可能无关。Lester 等试过随机数、常用词表嵌入与类别名；CoOp 在视觉语言模型中支持用短语嵌入或随机向量开始。相关任务上已学的提示也是有多任务历史后可用的起点。[CSPD 初始化](https://github.com/UCSB-AI/CSPD/blob/2fa3eac591edbeb0552b0af5e5c712d99d76a3f7/src/soft_prompt_distillation/training.py) · [Lester 等](https://arxiv.org/html/2104.08691v2#S3.SS2) · [CoOp 实现](https://github.com/KaiyangZhou/CoOp/blob/main/trainers/coop.py) · [SPoT](https://aclanthology.org/2022.acl-long.346/)

若之后单独比较，选同一长度、同一优化器、同一动作端初值和相同采样，只改变图文端的“复制空格／抽普通词”。两边沿用网络原来的嵌入缩放。看早期拟合速度和同一套 96 局成功率。当前排期仅讨论此项。

2026-12-09。本项目当前做法是：**图文端复制空格词嵌入，动作端独立高斯随机；续训直接恢复已学表。** 双端论文支持前两种初始化类别，`0.02` 和具体缩放由本项目实码确定。

## 当前两张表的精确定义

设 N 为每端提示行数，E 为已加载 Sidney π0.5 的语言词嵌入表。

| 表 | 初始化公式 | 行之间的关系 |
|---|---|---|
| `vision`，N×2048 | `Pv[i] = float(E[space_id]) × √2048` | 开始时全部行相同；随后是独立可更新的参数元素 |
| `action`，N×1024 | `Pa = torch.randn(N, 1024, device=模型设备) × 0.02` | 逐元素高斯采样；不是复制同一行 |

其中 `space_id = tokenizer.piece_to_id("▁")`，`▁` 是 SentencePiece 空白 piece。代码直接查 piece，而不是把字符串 `" "` 分词再取第一项；若查到 unknown ID 就报错。当前本地材料没有整数 ID 的运行回执，因此以该实际查询定义记录，不将别的 tokenizer 的编号套入。

`√2048 ≈ 45.254834`；动作端标准差为 0.02、方差为 0.0004，没有再乘 `√1024`。两张表都经 `detach().float().clone()` 创建 FP32 参数。`expand` 后的复制最终写成独立表，参数没有按行绑定；位置编号也随提示行递增。

实码：[size_prompts.py](../../../exports/visual-steering-1202/training/size_prompts.py) `PromptPair` L23、`train_prompt` L137–158、`_insert` L30。8/16/32/64 行的双端参数数目分别为 **24,576 / 49,152 / 98,304 / 196,608**。

## 为什么图文端要乘 √2048

OpenPI 的 `embed_language_tokens` 只查嵌入表；普通文字进入 `embed_prefix` 后，会乘 `sqrt(lang_emb_dim)`。我们的 Pv 插在该函数已经完成的输出里，因此初始化先乘同一尺度，与插入位置的普通文字向量对齐。后续 `_insert` 只做 dtype/device 转换和拼接，不重复乘方根。

这也说明“空格初始化”是从已有的非零嵌入开始。新增提示参与注意力和位置编号；动作端还有随机向量。这里保持的是原模型权重，初始网络输入已经包含两张提示表。

12 月 9 日在深圳正式训练的 venv 加载同一 `PaligemmaTokenizer`，词表共 257,152 项，`piece_to_id("▁")` 返回 **235248**，反查是同一字符。unknown ID 为 3。

实码：[嵌入查询](../../../exports/visual-steering-1202/training/upstream/openpi/models_pytorch/gemma_pytorch.py) L88–89；[原文字缩放](../../../exports/visual-steering-1202/training/upstream/openpi/models_pytorch/pi0_pytorch.py) L213–218；[提示插入](../../../exports/visual-steering-1202/training/size_prompts.py) L30–42、L69–80。这是本项目入口的明确尺度，不能从另一模型的宽度推换。

## 论文与代码分别支持什么

| 来源 | 实际初始化 | 对本项目的关系 |
|---|---|---|
| Gare 等，π0.5 双端实验 | PaliGemma 端为空格；动作端随机，因为没有词表。双端各 16 行 | 当前两端初始化类别直接参考此处；论文未列动作端随机分布、0.02、空白 ID 或方根缩放 |
| CSPD，固定 commit `2fa3eac…` 的 M2RL 实验 | 单张表，从词表排除 special IDs 后随机抽词嵌入，有放回；提示专用 generator 固定 seed=42 | 当前两组 64 行采用它的优化器/学习率配方；初始化仍沿本项目双端方案 |
| Lester 等，Prompt Tuning | 比较 `U(−0.5,0.5)`、从前 5,000 常见词抽嵌入、类别名嵌入；默认使用类别名，不足的行用抽词补齐 | 证明初始化是可比较的设计项；它没有规定机器人双端应复制空格或用高斯 0.02 |

一手来源：[双端论文 §7/Table 9](https://arxiv.org/html/2609.11310v1#S7)、[附录 B](https://arxiv.org/html/2609.11310v1#A2)；[CSPD 初始化函数](https://github.com/UCSB-AI/CSPD/blob/2fa3eac591edbeb0552b0af5e5c712d99d76a3f7/src/soft_prompt_distillation/training.py)、[M2RL 调用与 seed](https://github.com/UCSB-AI/CSPD/blob/2fa3eac591edbeb0552b0af5e5c712d99d76a3f7/experiments/m2rl/train_sp.py)；[Lester §3.2](https://arxiv.org/html/2104.08691v2#S3.SS2)、[作者实现说明](https://github.com/google-research/prompt-tuning/blob/main/implementation.md#creating-prompts)。

双端论文的[作者主页条目](https://ggare-cmu.github.io/publications/)目前给出论文/PDF，未附该实验代码入口；本次没有取得能核对其 `randn` 标准差或 tokenizer ID 的作者实现。因此上表只把明确写出的类别归于论文。

CSPD 的 `initialize_prompt_embeddings` 建立专用 `torch.Generator`，抽样不依赖此前模型构造消耗了多少随机数；M2RL 调用显式给 `seed=42`，并将抽出的嵌入复制成 FP32。这里是抽取不同词的整行向量，不是独立随机每个浮点数，也不是每行都固定同一个空格。

## FSDP、旧断点与推理加载的顺序

```text
新作业：加载 Sidney 基座 → 构造 Pv/Pa → FSDP 同步并分片 → 建优化器 → 更新
续训练：同样先构造模型结构 → 用 size_prompt.pt 覆盖 Pv/Pa
        → 恢复本 rank 的 optimizer、scheduler、RNG → 从保存步继续
推  理：加载基座 → 直接由 size_prompt.pt 构造冻结提示 → 推理
```

FSDP 用 `sync_module_states=True`，使同一次分布式作业的各 rank 从 rank 0 同步参数；它不负责让两个独立作业抽到相同初值。提示在 FSDP 包装前创建，优化器在包装后建立。续训时初始化只是先构造正确形状，恢复的已学表覆盖这些临时数值；推理入口不调用随机初始化函数。

存档包含：`size_prompt.pt` 中完整的 FP32 表和顺序；`prompt-rank-0/1.pt` 中各 rank 优化器、调度器与 RNG；`size_policy.json` 中基座、阶段和行数。已有两 rank CPU 回归对 8/16/32 行 task 和 16 行 guide 检查了保存后恢复、推理重载，表值均 exact。该回执证明旧表不会在恢复时被重新随机化。

实码：[构造/FSDP/优化器顺序](../../../exports/visual-steering-1202/training/upstream/rlinf/hybrid_engines/fsdp/fsdp_model_manager.py) L270–310；[FSDP 同步](../../../exports/visual-steering-1202/training/upstream/rlinf/hybrid_engines/fsdp/strategy/fsdp.py) L173–185；[runner 恢复顺序](../../../exports/visual-steering-1202/training/upstream/rlinf/runners/sft_runner.py) `init_workers`；[提示存取](../../../exports/visual-steering-1202/training/size_worker.py) L137–146、L214–228；[推理加载](../../../exports/visual-steering-1202/training/size_prompts.py) L96–116；[已有 exact 回执](../../../exports/visual-steering-1202/public/size-prompt-save-timing-1207.json)。

## seed 与 AdamW/Muon：目前能确认到哪层

两组 64 行共用 `train_prompt`，它不按优化器分支，因此初值的**规则**相同：同一空格行与同一高斯分布。优化器在初始化之后建立；AdamW 和 Muon 的实现本身不改变该初始化规则。

数据窗口由 `actor.seed=1000` 和全局样本位置决定，`PoolWindows.locate` 使用 `np.random.default_rng([seed, pos])`。相同行数、manifest、global batch 和位置得到相同窗口。**这不自动固定 Pa 的 Torch 随机抽样**：`train_prompt` 当前未传专用 generator，也未在函数里重置 Torch seed；已保存的正式入口、SFT worker 与 FSDP manager 没有把 `actor.seed` 设置为 Torch 初始化 seed 的调用。现有材料据此能确认同采样规则，不能据同一个配置数字宣称两个独立 64 行作业的初始 Pa 或每步 ε/t 逐值相同。

已有优化器回归另用了 `torch.manual_seed(1037)`，在相同小 fixture、相同梯度下对比本地分片实现和 CSPD 作者更新；该测试检验优化器数值实现，不是两份正式模型初值相同的回执。早期真实提示梯度检验用了 seed=316，也不代表正式作业的初始化 seed。

实码：[数据种子](../../../exports/visual-steering-1202/training/config/sidney_sft_base.yaml) L52、[窗口采样](../../../exports/visual-steering-1202/training/size_pools.py) `PoolWindows.locate`；[优化器回归](../../../exports/visual-steering-1202/training/check_size_prompt_optim.py) L37–47；[早期梯度检查](../../../exports/visual-steering-1202/training/check_size_training.py) L95–114。两组配方及训练预算见 [82](82_SORTING_QUEUE_AND_CSPD.md)，网络输入与监督见 [87](87_PROMPT_NETWORK_DATAFLOW.md)。
