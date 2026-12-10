# 排列方块的三批实验

深圳 1 机物理卡 5、6 共用官方 clean 的 50 条尺寸排序示教。所有训练都从同一份多任务 π0.5 权重出发或续接该配置已有的断点，全局 batch 为 32。[生产队列](../../../exports/visual-steering-1202/ops/size_experiment_queue.py) · [可执行的顺序验收](../../../exports/visual-steering-1202/ops/check_size_budget_queue.py)

| 顺序 | 训练断点 | 随后评测的顺序 |
|---|---|---|
| 1 | 动作专家 50,000，32 行 40,000。8 行已到 30,000，16 行取 20,000 | 原基座、动作专家、32 行、16 行、8 行 |
| 2 | 256 行 CSPD AdamW，50,000 | 256 行 50k |
| 3 | 256 行 CSPD Muon，50,000 | 256 行 Muon 50k |

12 月 10 日 12:34 替换未启动的两项 64 行训练。当前共七组裸跑，每组 96 局。[现行队列、学习率和动作块](98_MUON_QUEUE_AND_ACTION_HORIZON.md)

12 月 10 日 11:38 调整后三项。256 行沿用原 40k 学习率曲线，写完断点后延长 10k，期间 AdamW 学习率维持 0.001。两组 64 行尚未开始，各从零按 50k 的余弦曲线训练。三项正式评测都选择 50k。

12 月 9 日下午调整为每份权重仅跑一次 A 组原图＋整任务指令。八份权重各 96 局，共 768 局，两卡各 48 个环境。软提示随模型启用槽 1；外部 RPent 看图、报警和发纠正指令属于另一个推理条件。数据处理另排。16 行收到停止指令时，旧进程已保存 20,300 步，评测固定读取指定的 20,000 步。

## 初景与指令

原版 RoboTwin 的默认评测从候选种子 100000 开始。专家在每个初景执行一次任务，通过规划判据及环境成功判定后，重置同一初景给被测策略。本项目取首批 96 个验收通过的种子，记录每个候选的结果。服务、渲染或执行设施异常时重试原种子。预筛只保留场景与结果回执。[官方评测源码](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/script/eval_policy.py#L144-L239) · [当前预筛程序](../../../exports/visual-steering-1202/ops/size_official_cohort.py)

文字取本任务训练示教中逐字出现过的 33 种原句。各模型的裸跑共用逐场审核的 v2 清单和 96 组固定的种子、原句，运行结果保存原句和清单哈希。旧 384000 段协议的成绩另行存放。[现行 96 对种子、原句及来源示教](86_FIXED_EVALUATION_96.md) · [评测读表入口](../../../exports/visual-steering-1202/inference/size_eval_episode.py)

候选从 100000 到 100104，9 个未通过。训练示教使用 0–50 之间的 50 个种子。初版清单使用 28 种原句。审核后 7 局换成同场景有效、描述最终顺序的原句，正式版共 25 种，覆盖相同的 96 个场景。[v1 归档](../../../exports/visual-steering-1202/public/size-official96-training-seen-v1.json) · [v2 固定清单](../../../exports/visual-steering-1202/public/size-official96-training-seen-v2.json)

又通过实际策略评测环境重置了 100000 和 100004。这两局的三块积木分别对应左／右／左和右／左／右，重新得到的种子均与分配表相同。六个物体的初始中心坐标，与专家筛查时记录值的最大差为 0。两句原文也通过正式语言设置接口载入。[逐场重置回执](../../../exports/visual-steering-1202/public/size-sorting-phases-dec09.json)

## 一行提示和两种优化器

每行代表一个可训练的虚拟 token，向量宽度由它进入的网络层决定。训练时优化这些向量，推理时把它们和真实输入一同送入模型。π0.5 图文端宽 2,048，动作端宽 1,024。本项目说“256 行”指两端各 256 行。CSPD 的单端宽 2,880，与本项目两端相加的 3,072 接近是模型结构的结果；提示长度和插入端数都是实验选择。

| 模型及设置 | 提示形状 | 可训练参数 |
|---|---|---:|
| 已发表的 π0.5 双端设置，亦为本项目 16 行 | 16 × 2,048 加 16 × 1,024 | 49,152 |
| 本项目 8／32／64 行 | 每端各 8／32／64 行 | 24,576／98,304／196,608 |
| 本项目 256 行 | 256 × 2,048 加 256 × 1,024 | 786,432 |
| CSPD 的 GPT-OSS-20B 设置 | 单端 256 × 2,880 | 737,280 |

两篇工作的插入位置和模型宽度不同。既有 π0.5 论文在三项 RoboCasa 抓放或操作任务中冻结基座，每任务用十条示教训练提示。CSPD 用提示蒸馏语言专家。这里复用 CSPD 的优化器和学习率设置，两个 AdamW 长度在同样 40,000 步内做余弦下降 0.01 → 0.001，Muon 为 0.03 → 0.003。[π0.5 双端实验第七节](https://arxiv.org/html/2609.11310v1#S7) · [CSPD 来源代码](https://github.com/UCSB-AI/CSPD/blob/2fa3eac591edbeb0552b0af5e5c712d99d76a3f7/experiments/m2rl/train_sp.py) · [GPT-OSS 配置](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json)

AdamW 按各参数自己的梯度历史调整步长。Muon 对整张二维表的动量方向做五次 Newton–Schulz 迭代，减弱少数强方向对单步更新的支配。FSDP 训练需要先还原每张表的完整更新方向，再写回各卡持有的分片。64 行的两张表已用 CPU 双进程 FSDP 与 CSPD 参考实现逐步对照，含第 2 步重载，四步的最大参数差均为 0。两种优化器在机器人的闭环效果由最后一批 96 局对照检验。[分片实现与验收](../../../exports/visual-steering-1202/training/check_size_prompt_optim.py) · [PyTorch Muon](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Muon.html)
