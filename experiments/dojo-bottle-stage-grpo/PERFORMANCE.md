# 投瓶判定与整轮耗时

## 只省同一次判定里的第二次投影

判定仍然每个物理控制动作执行一次。原实现先求瓶和桶的投影及下沿，再在满足高度差时重新读取这两个物体，计算投影并判断包含关系。新版使用同一次调用已得到的两个多边形及其上下沿，保留高度差闭区间、严格包含、上沿低于桶口和下沿容差。下一动作重新读姿态。四瓶完成和双臂归位继续沿用 Dojo。优化只挂到本次环境进程的判定函数。[Dojo 判定源码](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/reward_manager/func_parser.py) · [Isaac Lab 的同物理状态复用](https://docs.nvidia.com/isaaclab/2.3/references/extensions-changelog)

原模型首次独评沿用原判定。每隔 47 次调用，在同一真实仿真状态、同一瓶和桶上运行两种实现，交替先后顺序。两个进程分别保留正例、反例、耗时和差异数。两份对照均出现正例且逐例一致后，首个训练轮在两卡交换实现，第一批为 5 卡原版、6 卡新版，第二批相反。记录每波调用数、耗时和实际执行动作量。两个布局波次的端到端时间会受结束步及重置重试影响，配对判定给出更直接的单项估计。

## 速度比较口径

上版 17 个常规轮平均 38.7 分钟。两卡同时跑，按每波较慢的一卡计墙钟。物理推进约 17.2 分钟，运行投瓶等判定约 6.0 分钟，重置约 5.7 分钟，渲染约 1.1 分钟，更新约 42 秒。独评轮单独看。物理写入、仿真步进、场景更新的主机端计时均包含在物理推进内，合计时只计一次。

下一项根据实测占比选择。若场景写入或读回突出，先定位两次物理状态改变之间的重复读取或同步。若原生步进突出，先在短回放上用 Isaac Sim Tracy 区分 PhysX 内部计算和 CPU 等待 GPU，然后按相同动作、相同布局复核。改变物理步长、控制频率会改变接触和训练分布，属于另一项实验。[Isaac Sim 5.1 性能手册](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/reference_material/sim_performance_optimization_handbook.html) · [官方 Tracy 使用说明](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/utilities/debugging/profiling_performance.html)

## 回滚

在本实验运行目录创建空文件 `geometry-use-original`，新一批仿真即恢复原函数，四阶段训练继续。两个实现均保留。完整切回整局奖励时使用切换回执中的旧第 28 轮恢复点和保存的旧设置。两版独立保留曲线、检查点和最佳模型。
