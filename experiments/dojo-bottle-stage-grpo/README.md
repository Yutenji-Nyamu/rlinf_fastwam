# Dojo 丢瓶子 · 四阶段 GRPO

同一布局采 8 局。每到一个新阶段，只比较从该阶段开始选过动作的轨迹。只要同组既有完成也有失败，就分别鼓励和抑制它们在该阶段选的动作块。整组结果一致时，该阶段的优势为零。第四个目标同时要求四瓶入桶和双臂归位。[Temporal GRPO，第 5.4 节](https://arxiv.org/html/2608.13026v1#S5.SS4) · [Dojo 任务](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/task/RoboDojo/tasks/put_bottles_into_dustbin.py)

## 从环境到更新

1. Dojo 每步判成功和投瓶进度，保存前三瓶的首次达成步数与整局成功。训练时按里程碑传递官方累计分的增量，依次为 0.10、0.15、0.15、0.60。投完四瓶但双臂尚未归位，累计仍为 0.40。
2. RLinf 保留每局所有 50 步动作块及有效掩码。以模型看图、选出动作块时的进度决定这块属于哪一段。跨阶段的块只计一次。两个里程碑在同一块内同时发生时，中间阶段没有单独一次决策。
3. 每段分别将完成记 1、未完成记 0，只在同布局的有效成员内标准化。沿用 RLinf 的样本标准差、裁剪损失和动作块粒度。优势直接进入原有损失，零优势在后续仍为零。一次优化同时学习四段。[RLinf 的 GRPO](https://github.com/RLinf/RLinf/blob/main/rlinf/algorithms/advantages.py) · [StructRL 的阶段奖励实现](https://github.com/amazon-science/StructRL/blob/main/structrl/timing_reward.py)

## 正式训练与评估

原始 Dojo π0.5，每 50 个动作看图，每局最多 700 步。两卡各 32 并行，每轮两批共 128 局，每组 8 局。噪声 0.5，学习率 5e-6，PPO 裁剪 0.2，每轮更新两遍，上限 300 轮。独评保留原生画面和原生任务成功条件，在相同的 32 个布局比较整局成功率、平均瓶数、前三瓶到达率和到达三瓶后的成功率。基准及第 2 轮评估，此后每 10 轮评估。模型和优化器均从零轮启动。

最新完整检查点每轮滚动写到快盘。训练后固定评估的官方前 25 局严格创新高时，保存完整最佳点到归档盘。旧整局奖励版在第 28 轮保留完整恢复点，其成绩与新训练分别记录。

## 复核入口

首轮真实更新完成，128 局训练成功 21 局，第 1 轮完整检查点的三个动作专家张量抽查均有变化。原模型固定独评为 20/32，30/32 投进前三瓶，平均 3.56 瓶。比较学习效果请看同组固定评估的后续轮次。[逐轮独评和训练记录](results.json) · [本项目现在与历次加速总索引](../../docs/performance/ACCELERATION_INDEX.md)

[几何、计时与回滚](PERFORMANCE.md) · [实际验证与训练回执](results.json) · [正式配置](formal.yaml) · [环境与动作块接入补丁](runtime.patch) · [阶段优势](../../rlinf/algorithms/bottle_stages.py) · [投瓶判定](../../tools/dojo_grpo/bottle_geometry.py)

历史复核在实验机上完成，逐局输入沿用旧版前 27 轮的结束步、前三次里程碑和官方分数。测试沿正式算法入口计算优势，另按动作步区间和样本标准差逐块独立复算。公开样例使用手工构造的一组四阶段轨迹，可直接运行。[独立小测试](test_bottle_stage_example.py) · [历史复核脚本](test_bottle_stage_grpo.py)
