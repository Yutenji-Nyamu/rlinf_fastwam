# Dojo 丢瓶子 · 物理步进与仿真线程

每卡四个仿真进程，每个带八个场景。两个卡同时运行，一批墙钟取较慢卡。Kit 和 TBB 工作线程上限从 32 改为 16，实测 402.9 → 401.7 秒，差 1.2 秒（0.30%）。正式训练继续用 32。两种设置各测一批，配对重放逐局动作；附加的 32 线程复测还开了性能采样。

当前已对齐的普通轮 63, 64 平均 14.74 分钟，物理步进 6.13 分钟（42%）。Dojo 向仿真器写入目标，推进接触、碰撞和关节动力学，取回结果，再更新场景。实现显式要求 GPU 物理；CPU 仍负责提交、等待和处理位姿变化。每个动作有 10 个物理小步，700 个动作乘每轮两批，最长路径约 14,000 个物理小步。[Dojo 环境](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/environment/base_env.py) · [GPU 开关定义](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physx/docs/api/python.html) · [PhysX 异步求解和结果回收](https://nvidia-omniverse.github.io/PhysX/physx/5.7.0/docs/Threading.html)

## 相同布局、动作和固定模型的比较

| 工作线程上限 | 5 卡整批 | 6 卡整批 | 各固定分片的物理步进范围 | 32 局固定动作成功 | 另 32 局模型闭环成功 |
|---|---:|---:|---:|---:|---:|
| 32 | 402.9 秒 | 401.2 秒 | 168.7–173.7 秒 | 17/32 | 11/32 |
| 16 | 401.7 秒 | 401.0 秒 | 165.9–173.0 秒 | 17/32 | 14/32 |
| 32 复测，带剖析 | 418.7 秒 | 412.6 秒 | 168.9–179.6 秒 | 17/32 | 15/32 |

两个线程设置都读回了 8 个工作进程的生效配置。物理工作线程保持 8，PXR 和 OpenBLAS 保持 32。固定动作回放里，32/32 局入桶时刻、成败和结束步相同；620 次比对的瓶子位置最大差 0 毫米。模型首个动作块使用相同噪声和相同状态，头、左腕、右腕三图平均像素差的布局中位数依次为 0.63、0.59、0.61（0–255），12 个关节动作均方根差的中位数为 0.19°。闭环成功率的单批波动应和重复运行一起看。[官方线程设置](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/reference_material/sim_performance_optimization_handbook.html#cpu-thread-count-optimizations)

## 求解、等待与控制

5 卡一个分片取 50 个小步的 CPU 时间窗口，共 1134 毫秒。窗口内本进程记录到 17,150 段 CUDA kernel 活动，合并重叠的 kernel 和显存搬运后占 143 毫秒（12.6%）。耗时前列的核为 solveStaticBlockTGS（41.6 毫秒）、artiSolveInternalConstraintsTGS1T（23.0 毫秒），在算关节与接触约束。其余时间包含主线程工作、调度和等待，也可能有同卡另外三个进程的 GPU 工作。这份局部时间线无法再把这三类耗时精确拆开。6 卡另存了 Tracy 原始捕获。[NVIDIA Tracy 使用说明](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/utilities/debugging/profiling_performance.html)

6 卡另一个分片的 Tracy 捕获中，取执行动作后段最后 50 个完整回收。它们分布在 1.85 秒内，原生 C++ 同一线程先等物理求解完成，再把物体的新位姿同步到场景。回收累计 1.380 秒，等待占 0.340 秒，位姿同步占 1.040 秒（回收的 75%）。同步内部包含写 USD 场景、解析属性变化和通知监听器；场景更新会在模型没有取图的物理步发生。Tracy 测原生墙钟，Kineto 测另一进程的 CUDA 活动，两份数据各用各的分母。[NVIDIA 剖析工具说明](https://github.com/NVIDIA/omniperf/blob/main/dev/docs/profiling-guide.md)

物理段下一项短测可只停写速度字段。原部署记录里位置和速度都逐步写回 USD。NVIDIA 提供独立的 `/physics/updateVelocitiesToUsd` 开关，允许相机继续得到位置，物理求解器仍计算速度。现有任务直接按瓶子位置和姿态判分；A/B 应先核对资产、重置和控制器的速度读取路径，再对照相同动作下的位置、三相机、投瓶与墙钟。上述位姿同步总耗时含多个字段和回调，速度字段的实际收益待测。[Omni Physics 速度写回说明](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/ux/source/omni.physx.ui/docs/dev_guide/sim_management.html)

5 卡取 5 次控制动作，50 次物理回收调用累计 1.039 秒，同一采样中 USD 变化回调累计 0.149 秒。回调可能嵌在结果回收调用内，读图时应分别看各行。

6 卡取 5 次控制动作，50 次物理回收调用累计 1.239 秒，同一采样中 USD 变化回调累计 0.138 秒。回调可能嵌在结果回收调用内，读图时应分别看各行。

**可用的现成开关。** 同步 RLinf 可用环境与策略流水线把模型推理藏在仿真后面。这里推理仅占 22 秒/轮，理想上限约 2.5%；现有单卡原生服务还按一个批次接收动作，要保证两个流水段的独立复位、分组与数据顺序。Isaac 的 Fabric 位姿同步曾使 200 步短回放明显变快，但同动作下有瓶子偏移 15.5 厘米。PhysX 求解器的迭代次数会改变接触和抓持精度。正式基线保留当前物理设置。[RLinf 配置](https://rlinf.readthedocs.io/en/latest/rst_source/reference/configuration.html) · [PhysX 性能实践](https://nvidia-omniverse.github.io/PhysX/physx/5.4.0/docs/BestPractices.html) · [Dojo Fabric 实测](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/docs/performance/DOJO_BOTTLE_FAST_EVAL.md)

**下一项优先复用 RoboScope-Kit 的控制状态补丁。** 五个控制动作触发 3,360 次夹爪读数，共约 0.29 秒。Dojo 张量接口默认使用 CPU，获取一个夹爪时仍会克隆整批关节张量，再深复制一行。现成补丁的 CPU 快路径直接创建独立 NumPy 副本，并在同一次双臂下发时只展开一次控制命令。固定提交的原补丁已经在保存的部署源码副本上通过 `git apply --check`。短测先确认关节张量设备，逐项核对双臂和夹爪的控制目标、瓶子位姿和入桶时刻，比较两批墙钟及控制耗时。整轮控制约 95 秒，这是整个控制段的上界。补丁尚未覆盖控制队列补缺和记录上次命令之间的重复读取；等首项实测后再看是否值得合并。[可复用补丁](https://github.com/MINT-SJTU/RoboScope-Kit/blob/30158a77ae222701f5c31c327ebdc5085281b6fa/benchmarks/robodojo/patches/control-state.patch) · [Dojo 控制队列](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/robot_manager/control_manager.py) · [Isaac Lab 关节状态实现](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/assets/articulation/articulation_data.py)
