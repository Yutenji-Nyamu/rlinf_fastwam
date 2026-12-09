# 排列方块的三批实验

深圳 1 机物理卡 5、6 共用官方 clean 的 50 条尺寸排序示教。所有训练都从同一份多任务 π0.5 权重出发或续接该配置已有的断点，全局 batch 为 32。[生产队列](../../../exports/visual-steering-1202/ops/size_experiment_queue.py) · [可执行的顺序验收](../../../exports/visual-steering-1202/ops/check_size_budget_queue.py)

| 顺序 | 训练断点 | 随后评测的顺序 |
|---|---|---|
| 1 | 动作专家 50,000，32 行 40,000。8 行已到 30,000，16 行取 20,000 | 原基座、动作专家、32 行、16 行、8 行 |
| 2 | 256 行 CSPD AdamW，40,000 | 256 行 |
| 3 | 64 行 CSPD AdamW 与 64 行 CSPD Muon，分别 40,000 | 64 行 AdamW、64 行 Muon |

每项先裸模型，后开 RPent，各 96 局，八项共 1,536 局。数据处理另排，三批完成后接瓶子 GRPO。16 行收到停止指令时，旧进程最后已保存 20,300 步。选择器固定读取 20,000 步完整存档。

## 初景与指令

原版 RoboTwin 的默认评测从候选种子 100000 开始。专家在每个初景执行一次任务，通过规划判据及环境成功判定后，重置同一初景给被测策略。本项目取首批 96 个验收通过的种子，记录每个候选的结果。服务、渲染或执行设施异常时重试原种子。预筛只保留场景与结果回执。[官方评测源码](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/script/eval_policy.py#L144-L239) · [当前预筛程序](../../../exports/visual-steering-1202/ops/size_official_cohort.py)

文字取本任务训练示教中逐字出现过的 33 种原句。对一局，先按官方返回的三个物体和手臂展开该场景合法的 seen 句式，取两者交集，再在不同候选原句间均匀抽一句。一次冻结全部种子、合法手臂、原句及来源示教编号。八个模型、两种推理方式共用同一张表，运行结果保存原句和清单哈希。旧 384000 段协议的成绩单独存放。[评测读表入口](../../../exports/visual-steering-1202/inference/size_eval_episode.py)

12 月 9 日已冻结 96 局。候选从 100000 到 100104，9 个未通过。训练示教使用 0–50 之间的 50 个种子。本轮 96 句都能追溯到训练原句，实际抽到其中 28 种。逐种子的文字、训练示教编号、初始姿态和专家判定见[冻结清单](../../../exports/visual-steering-1202/public/size-official96-training-seen-v1.json)。分配哈希为 `fe7248adbae11fc61a4e6e4f11414f4f4028d123ecd884a9c3448c834771a1bc`。

## 一行提示和两种优化器

每行代表一个可训练的虚拟 token，向量宽度由它进入的网络层决定。π0.5 图文端宽 2,048，动作端宽 1,024。本项目说“256 行”指两端各 256 行。

| 模型及设置 | 提示形状 | 可训练参数 |
|---|---|---:|
| 已发表的 π0.5 双端设置，亦为本项目 16 行 | 16 × 2,048 加 16 × 1,024 | 49,152 |
| 本项目 8／32／64 行 | 每端各 8／32／64 行 | 24,576／98,304／196,608 |
| 本项目 256 行 | 256 × 2,048 加 256 × 1,024 | 786,432 |
| CSPD 的 GPT-OSS-20B 设置 | 单端 256 × 2,880 | 737,280 |

两篇工作的插入位置和模型宽度不同。既有 π0.5 论文在三项 RoboCasa 抓放或操作任务中冻结基座，每任务用十条示教训练提示。CSPD 用提示蒸馏语言专家。这里复用 CSPD 的优化器和学习率设置，两个 AdamW 长度在同样 40,000 步内做余弦下降 0.01 → 0.001，Muon 为 0.03 → 0.003。[π0.5 双端实验第七节](https://arxiv.org/html/2609.11310v1#S7) · [CSPD 来源代码](https://github.com/UCSB-AI/CSPD/blob/2fa3eac591edbeb0552b0af5e5c712d99d76a3f7/experiments/m2rl/train_sp.py) · [GPT-OSS 配置](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json)

AdamW 逐参数更新。Muon 对整张二维表的动量方向做五次 Newton–Schulz 迭代。FSDP 训练需要先还原每张表的完整更新方向，再写回各卡持有的分片。64 行的两张表已用 CPU 双进程 FSDP 与 CSPD 参考实现逐步对照，含第 2 步重载，四步的最大参数差均为 0。[分片实现与验收](../../../exports/visual-steering-1202/training/check_size_prompt_optim.py) · [PyTorch Muon](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Muon.html)
