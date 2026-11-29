# Dojo 丢瓶子 GRPO 的仿真并行与耗时

2026-11-29。正式配置为两张卡、每卡 32 个环境、每组 8 局、每轮 128 局。以下实测覆盖新版本的前三轮，另取一段动作执行做进程采样。短测运行在 CPU，正式训练沿用原配置。[汇总数据](PARALLELISM_DATA.json)

## 一轮怎么跑

两张卡各启动一个 Isaac 仿真进程，各管 32 个环境。两卡同时完成第一批 64 局，再采第二批 64 局。完成 128 局后计算本轮优势并更新 π0.5。每个环境按顺序执行动作，模型每 50 步看一次新观测。

| 层级 | 实际执行 | 实测 |
|---|---|---|
| 两张卡 | 两套仿真同时运行 | 逐批匹配前 6 批、384 局。从各卡开始重置到完成采样，两卡时间窗的交集除以并集，合计为 **88.2%**。每批结束时差平均 93 秒，最大 163 秒。 |
| 同卡的 32 局 | Python 为各环境整理动作，然后一次调用把这一步的全部活动环境交给 Dojo。底层物理步进面向整批场景。 | 6 批里实际执行了满额动作槽的 **94.0%**。提前成功留下约 6% 空槽。这是动作数口径，整轮时间收益要另测。 |
| 同一局的连续动作 | 下一步依赖当前接触、位姿、成功状态。50 步动作仍按顺序推进。 | 此处改变步长或控制频率会改变机器人所经历的运动。 |
| 学习 | 新的参数更新等本轮两批轨迹齐备。 | 两个常规轮总计 39.57、38.12 分钟，采样 38.41、36.95 分钟，参数更新 41.9、40.0 秒。另一个带独评的轮次合计 68.07 分钟。 |

时间窗包括控制、模型往返和等待。在两卡都执行动作的 37.5 秒内，共有 30 次按进程配对的 GPU 采样，29 次两边的仿真进程同时有计算活动。两路仿真进程的 SM 利用率中位数为 5% 和 3%，主线程各占用一个 CPU 核约 79% 和 87%。这是一个短窗。每卡的物理工作发生在一个场景内。当前启动日志写的是 CPU 环境设备，Dojo 创建场景时另用 `overwrite_gpu_setting(1)` 指定 GPU PhysX。两项设置分别作用于环境数据接口和原生求解器。[Dojo 原生批量动作](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/src/eval_client/eval_env.py) · [物理步进](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/environment/isaac/direct_rl_env.py) · [NVIDIA GPU 开关定义](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.0/extensions/runtime/source/omni.physx/docs/api/python.html)

## 18 分钟花在哪里

按每批最后结束的一卡计算，两批折合一轮。6 个训练批中，`sim.step` 平均 **17.9 分钟**，场景重置 **5.8 分钟**，投瓶等任务判定 **5.1 分钟**。参数更新约 **0.7 分钟**。第一轮另有 A/B 判定计时，两种任务结束时间和布局难度会影响各批耗时。

正式进程已有调用栈采样接口。在下一轮动作执行中，抽到 26 份主线程正在工作的调用栈。16 份处于 PhysX 的 `fetch_results()`，这个函数取回本步结果；其中 7 份还在执行 USD 场景变化通知，包括 5 次场景属性收集、1 次场景树更新和 1 次视口变化通知。其余 9 份停在原生调用边界，内部求解、同步等待的精确占比需要 CPU/GPU 时间线。这里按活动主线程抽样，7/16 不能换算为整轮时间。另一次在批次结束处采到两个进程都在等下一条 RPC，动作推进与批间等待有不同的性能特征。

本机 Isaac Lab 已按 headless、无直播和无录像的条件关闭默认视口渲染请求。上面的场景和视口通知仍实测存在。优先在一次固定动作回放用官方 Tracy 对齐物理返回、USD 通知及相机三路，测准这部分，再决定是否精简具体监听器。默认窗口的视口、场景通知和策略需要的相机画面是三条不同的路径。[NVIDIA 性能手册](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/reference_material/sim_performance_optimization_handbook.html) · [Isaac Sim 5.1 Tracy](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/utilities/debugging/profiling_performance.html)

## RT2 的提速能借多少

RT2 移罐入锅前后都是 48 局，10 步动作块，训练批量 512、微批 256。原来一个子进程用线程池向 48 个环境提交工作，重置时须取得所有环境共用的锁。后来拆成四个独立仿真进程，各自管理 12 个环境，父进程并发发请求并按原索引合并。比较相邻训练段末尾各 8 个有效记录，中位采样 **18.8 → 10.0 分钟**，独评 **24.8 → 12.1 分钟**，学习更新 **144.4 → 157.1 秒**。同期还调整了原生场景与渲染器的生命周期，机器负载也有变化。两倍左右是这次 RT2 仿真调整的观察值。[分进程的实现及验证](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/2899bbe84d63f6c4536fd0544553809c49e828fd/experiments/rt2-fastwam-switch-192/sharded-simulator) · [阶段计时](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/dbf2e488f41ba9ffe1489b653d1f7a0f0e1ecd83/experiments/rt2-fastwam-switch-192/microbatch-resume/rlt-runtime.json)

Dojo 已有单卡整批物理推进，Python 仍逐环境打包控制量，任务判定也有逐环境工作。因此可用固定的 **1 进程 × 32 环境** 对 **2 进程 × 16 环境** 做短对照。两侧保留相同布局和动作以及完整的八局组，交叉换卡，比较同一工作量的耗时、三路相机、瓶数、成功标记、终止步和显存峰值。多开进程可能重叠 CPU 工作，也会多开一个 Isaac 实例和相机缓冲区。以整批速度和峰值显存决定是否采用。[Isaac Gym 的批量物理架构](https://arxiv.org/abs/2108.10470) · [ManiSkill3 的 GPU 并行仿真](https://arxiv.org/abs/2410.00425)

## 已短测的控制优化

RoboScope Kit 为 Dojo 提供了可选的关节状态读取复用补丁，默认关闭。当前部署源码仍在每次查询时复制整批关节状态，然后深拷贝选中环境的切片。短测直接把上游补丁应用在源码临时副本，用已录的 32 份观测构造 CPU 关节张量，交替测新旧读取实现。每组共 128 次双臂和夹爪读取，12 组计时中位 **3.46 → 1.29 毫秒**，320 组返回数组逐项一致。只算每个动作一次的插值入口，按每批 700 步、每轮两批，量级约 **3 秒/轮**。物理子步内展开控制指令还会读关节，另一段调用仍有单独测试价值。单项节省 63%，整轮收益尚未实测。[RoboScope 原补丁](https://github.com/MINT-SJTU/RoboScope-Kit/blob/30158a77ae222701f5c31c327ebdc5085281b6fa/benchmarks/robodojo/patches/control-state.patch) · [默认开关](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/robodojo/benchmark-manifest.json)
