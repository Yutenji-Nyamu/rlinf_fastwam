# 方块排序在哪个时刻算成功

π0.5 每次规划 50 个关节动作。每个动作由 TOPP 转成一段速度轨迹，仿真需走多个物理小步。在安装的 RoboTwin 环境和官方公开实现里，单步顺序是推进物理、调用任务成功条件、首次满足时设 eval_success 并立即返回。尺寸排序的条件是三个积木按序、间距符合要求、两爪都开。成功是一个可以出现后又消失的状态。基座正式 192 局中，132 局成功，128 局的首次成功位于 50 动作块的中间。首次命中至块末的中位距离为 24 个动作，仅凭这个数字还不能判断最终成功数会少几局。

[官方 RoboTwin 动作循环](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/_base_task.py#L1599-L1611) · [OpenPI 的 LIBERO 循环，每个环境动作读 done](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/main.py#L129-L143) · [ManiSkill 区分 success_once 与 success_at_end](https://github.com/mani-skill/ManiSkill/blob/main/docs/source/user_guide/learning_from_demos/setup.md)

实测独立于正式打分。先在同一个已冻结基座队列抽 12 个成功和 4 个失败，加 4 个距官方排序几何阈值最近的成功现场。完整回放原策略实际发出的 50 步动作块。官方通常在成功时中断执行，本实验执行完剩余动作，在每个物理小步、每个动作末尾及每 5、10、50 个动作末尾分别记下首次成功。两种执行各用两张卡交叉跑同样的固定动作，比较每块结束的机器人和物体状态。若有原先成功的现场在整个已录动作内没有被块末评分看到，再让同一原策略按原噪声规则继续规划，直到块末成功或达到 1,200 步上限。抽样与边界压力样本分别统计。

正式配置沿用每个物理小步评分、先判断开爪和 CPU 并发规划。两卡独立补位的历史八组上界是 0.85%，这项从优化待办移除。[评测配置与同动作校验](109_SORTING_SIMULATOR_TRIALS.md)
