# 排序评测和训练的耗时分解

## 正式评测

六组已完成的双卡 96 局，从启动环境进程到最后一局写出结果，耗时 17.0 至 19.4 分钟。按不重叠的墙钟区间拆解，第一批推理记录之前 499 至 516 秒，第一批至最后一批推理 505 至 664 秒，随后收尾 2 至 11 秒。策略服务载入发生在启动环境进程之前。第一批返回之前还包含该批的推理，环境启动、首次渲染和执行阶段分别取证。[六组时间记录](../../../exports/visual-steering-1202/public/size-eval-cost-dec10.json)

执行期又测了 8 个真实并发环境进程，各取一局开头的两次策略调用，共 100 个动作。每局中位耗时 63.1 秒，逐动作执行 57.4 秒，其中原生 TOPP 路径定时 52.5 秒，再往下查，枚举已安装求解器占 48.7 秒。取两次相机观测 3.2 秒，等待两次模型返回 1.4 秒。重复尝试导入三个可选求解器，引起同进程多个环境争用 Python 的导入锁。上述时间是带跟踪的调用耗时，子项已包含在父项；跨环境的等待可以重叠。[TOPPRA 源码](https://github.com/hungpham2511/toppra/blob/develop/toppra/algorithm/reachabilitybased/reachability_algorithm.py)

| 改动 | 同输入测量 | 应用范围 |
|---|---|---|
| 复用专家预筛时记录的场景描述，直接建立真正用于打分的场景 | 原来每局先建一个临时场景只取物体和臂的描述，再建一次真实场景。新旧实现各在独立进程执行。成功局初始化从 53.48 到 14.66 秒，失败局从 55.18 到 20.86 秒。 | 有同一安装版原生环境哈希、有成功专家回执、同任务同种子的尺寸排序裸评；正式场景仍从头执行真实 reset。 |
| 每个进程只检查一次当前安装的 TOPPRA 求解器 | 完整动作执行在成功局从 13.69 到 13.26 秒，失败局从 37.12 到 36.61 秒。12 线程用同一原生函数跑 240 段路径，交换先后顺序，中位从 1.358 到 1.293 秒，约省 4.8%。 | 固定 Python 环境的裸评进程。保留原有求解器选择、轨迹求解及每一步物理。 |
| 使用策略实际读取的三相机和观测周期 | 沿用已有 RoboTwin 的 50 步动作块、每个策略输入保留三相机，逐动作记状态与官方终局。Dojo 的经验是检查相机与仿真对象跨批的生命周期。 | 适合按任务打分。逐动作数据采集有独立的图像覆盖要求。 |

对上述两项新增改动各用同一成功局 100077、失败局 100000 独立新建场景，逐个重放保存的 401 和 1,200 个动作。比较动作、双臂 qpos 和 TCP、各块位姿、每步成功信号、每个策略边界与末帧的三相机像素。两种改动的对照都逐字节一致，终局与原轨迹也一致。原始启用回执和完整哈希可下载。新表满负载的端到端速度随正式成绩另报。[同轨迹回执](../../../exports/visual-steering-1202/public/size-eval-ab-dec10.json) · [复现实验](../../../exports/visual-steering-1202/ops/size_solver_replay.py) · [原生求解器并发测试](../../../exports/visual-steering-1202/ops/size_solver_threads.py)

评测后续先看**全波次首个策略输入之前的时间和整批完成时间**。若启动段仍占大头，分解 12 个场景依次建场、资产加载和相机预热；若执行段占第一，再拆动作规划、相机观测、模型批等待，以及最后少数慢场景拖延的时间。沿用双卡每卡 48 环境和物理参数。ManiSkill 将物理和带传感器吞吐分开测，Isaac Lab 还单列启动、纯仿真和带推理的每步耗时。[ManiSkill benchmark](https://maniskill.readthedocs.io/en/latest/user_guide/additional_resources/performance_benchmarking.html) · [Isaac Lab benchmark](https://isaac-sim.github.io/IsaacLab/main/source/overview/reinforcement-learning/performance_benchmarks.html)

## 现用的 RoboTwin 与 Dojo 设置

新种子表的原基座第一波 96 个环境，在进程启动后 126.55 秒返回第一批动作，原基座旧表为 501.45 秒。到第 161 秒，96 局均已保存首个真实策略输入。两表场景不同，单项改动的收益见上面的同轨迹对照。

新表原基座首批 96 局从进程启动到最后一局写出耗时 **700.62 秒（11 分 41 秒）**，旧表原基座相同区间 1,054.74 秒（17 分 35 秒）。首批成功 65/96，其中训练初景 31/48、顺延初景 34/48。另 96 个顺延初景计入最终 192 局成绩。若保持首波速度，每份权重的两批纯评测约 23 分 21 秒，另计模型加载和交接。[首批终局与时间回执](../../../exports/visual-steering-1202/public/size-train-origin-first-wave.json)

现有评测已复用三项历史设置。RoboTwin 每卡 4 个进程、每进程最多 12 个场景，共享该卡的批推理服务，每个场景保持自己的动作块与噪声种子。相机选择 `policy3`，执行直接关节动作时按需加载 cuRobo。Dojo 的逐卡图形设备绑定也复用到当前 5、6 卡，用同一卡的 Vulkan 渲染与 CUDA 计算。这些均已在本轮测量的基线中启用。[设备与环境启动](../../../exports/visual-steering-1202/ops/size_runtime.py) · [并发调度](../../../exports/visual-steering-1202/ops/size_experiment_queue.py)

## 再测当前正式评测的动作执行

新表第一波八个进程的前 100 个动作，中位用时 81.2 秒。求解器枚举的 200 次调用现合计 0.0001 秒。重新排序后，原生动作执行 68.9 秒，其中 TOPP 为 40.3 秒，内部求解实例初始化 32.6 秒，其中加速度约束展开约 13.0 秒。另一个大项是逐物理步官方终局判定，约 8,639 次、21.6 秒；两次取观测 5.3 秒、两次返回动作 1.5 秒。旧表对应窗口约 63.1 秒。新旧种子和共享机器负载均不同，消掉一项局部耗时不能直接折算出整轮加速。[采用后八个进程的数据](../../../exports/visual-steering-1202/public/size-eval-post-cache-dec10.json)

下一项按这个顺序测。先把每一侧固定的约束矩阵和随新路径变化的系数分开，检查能否复用固定布局、减少重复分配。其次检查排序终局的两个相邻块 x/y 容差比较能否采用等价标量短路，保持原来的浮点减法精度、严格不等式、检查频率和首次成功步。两者都需对相同输入复测，再决定是否采用。

TOPPRA 的关节加速度条件中，矩阵 `F` 由关节数决定，向量 `g` 来自加速度上下限。路径在各网格点的一阶、二阶导数则随动作而变。比较固定部分复用时保留原网格、插值方式和路径导数。[TOPPRA 的实现与公式](https://hungpham2511.github.io/toppra/_modules/toppra/constraint/linear_joint_acceleration.html)

终局条件的几何部分已经单独复测。在 12 条真实轨迹的 9,659 组积木位置（225 组满足几何条件）和 24 个阈值边界上，标量改写与官方判断的差异为零。单进程中位从 4.99 降到 0.25 微秒。其余开销还包括取物体位姿、读夹爪和同一进程内 12 个场景的等待。沿用官方整条判定，等同轨迹并发整局测出收益再决定是否替换。[输入、边界和计时](../../../exports/visual-steering-1202/public/size-geometry-cpu-dec10.json) · [测试源码](../../../exports/visual-steering-1202/ops/size_success_geometry_bench.py)

## 训练反向与前向

256 行 Muon、B32、双 H100 的采用配置中，反向 590–593 ms，前向 341–344 ms，更新 1.9–2.9 ms。图文前馈的前向线性投影约 89 ms，比两塔注意力的线性投影及动作塔前馈都重。反向重做的线性投影中，图文前馈约 35 ms，两塔注意力投影合计约 10 ms，动作前馈约 2.5 ms。这里统计了重做前向的部分，反向还要做真正的求导。[生产尺寸双卡对照](101_PROMPT256_MUON_STEP_COST.md)

为继续拆解反向，重新关联已有 32 行、B32 的 CUDA kernel 记录与触发它们的 autograd 算子。rank 0 本段累计 kernel 时间前三为逐元素与复制 211 ms、密集矩阵乘 178 ms、通信 77 ms。注意力批矩阵乘 41 ms、softmax 21 ms。两条 CUDA 流可以重叠。这是 32 行的实测，256 行恢复到第 1,608 步时另取其本身一次真实更新的双卡时间线。[32 行反向算子与归属](../../../exports/visual-steering-1202/public/size-backward-kernels-dec10.json) · [PyTorch Profiler](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)

1. **先分清哪些矩阵乘属于求导、哪些属于重算。** 32 行反向中的密集矩阵乘，约 121 ms 在两个矩阵求导节点，约 57 ms 出现在反向触发的线性层前向重算。下一步只对重复且昂贵的投影比较保存中间结果的收益。已有 256 行保存八层前馈投影、跳过末层无用输出，直接测得整步快 5.29%。[PyTorch 选择性重算](https://pytorch.org/blog/activation-checkpointing-techniques/)
2. **再定位大张量的乘法和复制。** 32 行的 77 ms 逐元素乘法中，约 58 ms 属于乘法求导节点。约 66 ms 复制中，类型转换和为了连续布局而复制都可见。256 行若有同样的主项，先对相邻且不改精度的运算做局部融合；用同一真实批次、噪声及权重核对 loss、梯度、更新值和整步时间。[PyTorch 局部编译](https://docs.pytorch.org/tutorials/recipes/regional_compilation.html)
3. **通信按实际等待排序。** 32 行已有记录显示参数汇集的一部分与计算重叠。256 行应在两卡时间线上扣除重叠，只对关键路径上的等待比较下一层预取。先前只改变取 loss 时机或复用零常量的对照没有整步收益。[NVIDIA 时间线定位方法](https://docs.nvidia.com/dl-cuda-graph/latest/troubleshooting/performance-issues.html)

共享冻结视觉特征、同批复用位置编码、选择性保存中间结果均有适用条件。新开其它任务时要使用其自身图像、相机预处理和固定视觉塔对应的特征库。更换计算精度、去噪步数或物理步长会改变实验条件。[适用条件](94_ACCELERATION_SCOPE_AND_MEASUREMENTS.md)
