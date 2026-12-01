# 训练加速索引 · RoboTwin 2.0 和 RoboDojo

<!-- dojo-bottle-current -->
## Dojo 丢瓶子当前正式设置 · 12 月 1 日

π0.5 GRPO 每轮采 32 组，每组从同一布局出发跑 8 局，共 256 局。两卡各开 4 个仿真进程，每进程 16 局，一轮采两批。模型每次最多推 32 局。独评用固定的 32 个布局和逐步渲染。[训练设置和曲线](../../experiments/dojo-bottle-stage-grpo/process-scaling/dec01/time-study/README.md)

| 省在哪一步 | 正式训练怎么做 | 实际测到了什么 |
|---|---|---|
| 准备场景、同时采更多局 | 关节策略跳过路径规划器预热。缩小 PhysX 碰撞缓冲区后，每卡由 32 路加到 64 路。 | 规划器开关使单批启动 40–47 → 17–20 秒。调并行后，同为 256 局，两个相邻普通轮 22:56 → 20:16。[启动对照](../../experiments/dojo-bottle-stage-grpo/process-scaling/settle-planner/README.md) · [并行与显存](../../experiments/dojo-bottle-stage-grpo/process-scaling/dec01/width-round.json) |
| 物理步进、关节控制 | 每个动作继续算 10 个物理小步，只在动作末向场景写位姿。双臂和夹爪共用当步的关节状态，场景省去速度副本。 | 相邻两版 256 局的物理部分 7:34 → 3:41，整轮 20:22 → 16:40。换版时也引入了阶段用时反馈。控制与速度写回另有各自的固定动作对照。[整轮分解](../../experiments/dojo-bottle-stage-grpo/process-scaling/dec01/time-profile/README.md) · [控制与速度写回](../../experiments/dojo-bottle-stage-grpo/process-scaling/training-control-velocity/README.md) |
| 三路相机 | 训练在模型重新看图及必要终止点渲染，开局 200 个预热物理步中取帧 10 次。 | 另测 10 → 5 帧，单批重置省 3.6–3.9 秒，正式配置选 10 帧。[画面、同噪声动作和耗时](../../experiments/dojo-bottle-stage-grpo/process-scaling/dec01/space-speed/README.md) |
| 投瓶判分 | 同一动作步，同一个瓶子和桶的几何判断只算一次，阶段分与成功判定共用。 | 第 9 → 11 轮，判分 105 → 66 秒，整轮 16:50 → 16:23，缩短 2.7%。 [判分实现、正式轮和回滚](../../experiments/dojo-bottle-stage-grpo/process-scaling/dec01/reward-step/README.md) |

第 11 轮两批场景重置共 3:59，执行动作时的物理步进共 3:56。 [分项计时与测量口径](../../experiments/dojo-bottle-stage-grpo/process-scaling/dec01/space-speed/README.md)
<!-- /dojo-bottle-current -->

**已复现的整轮加速**　[Dojo 丢瓶子四进程，37.9 → 16.2 分钟](DOJO_BOTTLE_SPEED.md)。含正式配置、普通轮与独评计时、并行取舍及回滚入口。

按花时间的地方查。表中标明测量单位，同一行内的前后值可直接对照。历史数据来自深圳系列实验，截至 2026-11-29。[成功实验、配置和权重索引](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/rlt-trials-20261119/experiments/success-registry/README.md)

[Dojo 仿真并行实测与 RT2 分进程对照](DOJO_PARALLELISM.md)覆盖两卡重叠、物理取回结果、场景通知和 RoboScope 控制短测。

[Dojo 仿真进程数、显存上限与正式整轮验证](DOJO_PROCESS_SCALING.md)。

[Dojo 两进程、物理回写与投瓶判定实测](DOJO_SPEED_TRIAL.md)。包括真实动作回放、冻结策略整局对照和可复用的测试代码。

| 卡在哪里 | 已采用的做法 | 实测结果及范围 | 找实现、数据 |
|---|---|---|---|
| Dojo 丢瓶子开局等待三相机交付画面 | 训练每 200 个预热物理步取帧 40 → 10 次，策略首帧仍等新画面。 | 两卡的单批重置从 116–117 秒降至 69 秒。固定动作的 32 局逐瓶时刻全部相同。 | [开局相机预热 40 次与 10 次对照、300/100 步计时、物理热点](../../experiments/dojo-bottle-stage-grpo/process-scaling/camera-warmup/README.md) |
| Dojo 训练时反复画模型不看的画面 | 训练每 50 个动作在下一次模型取图时渲染，保留终止点的必要同步；固定评估沿用逐步渲染。 | **倒液体整轮 69.8 → 51.9 分钟，少 25.6%**，两版各从原模型做一次真实的 128 局更新，动作数 50,130 / 50,131。更新后独评 7/32、5/32，原模型 6/32。当前丢瓶子沿用该开关。 | [两版配置与原始计时](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4762c5dd53825250003202d7b572e813acc5b874/experiments/dojo-pour-render-ab/measured.md) · [实现](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4762c5dd53825250003202d7b572e813acc5b874/experiments/dojo-pour-render-ab/pilot_hooks.py) |
| Dojo 每步判断瓶子是否入桶 | 在同一次判定中复用已算好的瓶、桶轮廓与高度，下一步由新位姿重新算。 | **1,832 次真实同状态配对，耗时少 19.6%，判定差异 0 次**。首轮交换两卡，原版和复用版每次分别 1.70、1.40 毫秒。训练已启用，可按批回滚。 | [投瓶源码](../../tools/dojo_grpo/bottle_geometry.py) · [实测与回滚](../../experiments/dojo-bottle-stage-grpo/PERFORMANCE.md) · [计时数据](../../experiments/dojo-bottle-stage-grpo/results.json) |
| RT2 clean RLT 的采样与独评 | 训练、独评各 48 个环境，分别分到 4 个仿真进程，每进程 12 环境。 | 移罐入锅相邻训练段，采样中位 **18.8 → 10.0 分钟**，独评 **24.8 → 12.1 分钟**。任务和批量一致，训练阶段与机器负载有差异。48 并行曾到 69.1 GiB；RT2 拨开关 64 并行曾耗尽显存。 | [各代配置、分项计时与显存](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/dbf2e488f41ba9ffe1489b653d1f7a0f0e1ecd83/experiments/rt2-fastwam-switch-192/microbatch-resume/rlt-exploration.json) |
| DSRL 的 SAC 更新 | 集中回传指标，使用融合 Adam，将 10 个 Q 一次批量计算。RT2 额外编译 Q，Dojo 用 foreach 批量更新目标 Q。 | 同一回放、批量 256 的单次更新，**RT2 104.09 → 91.04 毫秒；Dojo 105.86 → 76.96 毫秒**。取两次基线中较快的一次。11 月 5 日正式用于带 U 的两路 DSRL。 | [全部候选和数值验收](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4fbe8b6fe697fed5b5d48030eef043de98041a3c/docs/dojo_rl/24_DSRL_FP32_ACCEL_20261105.md) · [实现入口](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4fbe8b6fe697fed5b5d48030eef043de98041a3c/tools/dsrl_fp32_accel/README.md) |
| EXPO 重复读取随机抽中的轨迹 | CPU 按需缓存已解包的轨迹，按字节淘汰，历史部署上限 64 GiB。缓存命中时直接取训练窗口。 | 真实轨迹 A→B→A，第三次读取 **132 → 0.185 毫秒**，抽到的内容一致。2 机正式训练缓存热起来后，4 次学习调用平均 2.41 分钟，旧近 20 次约 11 分钟；这是不同训练时段的观察值。 | [缓存修正与验收](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/3685f54dfb8c5e2191dce02583c4cedac60a3237/docs/methods/expo-ft/REPLAY_CACHE_REVIEW_20261008.md) · [正式回执](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/3685f54dfb8c5e2191dce02583c4cedac60a3237/docs/methods/expo-ft/evidence/cache-20261008/formal-acceptance-20261009.json) |
| Filtered BC 为同一观测采 K 组动作 | 一次送入“环境数 × K”个输入，每组执行第一个动作块，全部样本用于估熵。 | 在 16 环境 × 2 批、每轮 32 局的短测中，同观测配对估计 **K=4 多 7.52 秒，占整轮 0.90%；K=8 多 17.91 秒，占 2.25%**。原先分两次调用的 1+3 另有记录，附录整轮图用整批重测。 | [正式采集脚本](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4c2f8658b3c209ec06ae628fad4f60f40ac61b27/research/full_batch_k_20261118/round_cost.py) · [逐 K 汇总](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4c2f8658b3c209ec06ae628fad4f60f40ac61b27/research/full_batch_k_20261118/summary.csv) |

## 11 月 29 日的首轮耗时

丢瓶子首轮共 **39.6 分钟**。采样占 38.4 分钟，含两批仿真；参数更新约 42 秒。拆开物理部分，Isaac 的 `sim.step` 每卡每批平均 8.8–9.0 分钟，两批合计约 18 分钟，占整轮约 45%。下一次值得在短回放中用 Tracy 看这段时间里 CPU、GPU 各在做什么。另一个小改动候选是测量 Dojo 重复复制刚体包围盒元数据的耗时。两者均可沿用现有控制步长、成功条件和固定评估。[本次逐项计时](../../experiments/dojo-bottle-stage-grpo/PERFORMANCE.md) · [Isaac Sim 5.1 Tracy](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/utilities/debugging/profiling_performance.html)

## 哪些暂时关闭，哪些只调资源

- RT2 已在动作块末取观测，Dojo 已有批量相机和按需读回。早期照 RoboScope-Kit 试过控制状态复用、关闭实时渲染限速和四个物理线程；同配置重复短测也超过动作差异阈值，当次保留原设置。后来单独对倒液体做完整 128 局渲染对照，才采用表中的按块渲染。[RoboScope-Kit 控制补丁](https://github.com/MINT-SJTU/RoboScope-Kit/blob/30158a77ae222701f5c31c327ebdc5085281b6fa/benchmarks/robodojo/patches/control-state.patch) · [本地对照记录](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4fbe8b6fe697fed5b5d48030eef043de98041a3c/docs/dojo_rl/25_DSRL_ACCEL_V2_20261105.md)
- DSRL 的 GPU 回放镜像在 RT2 比选中组合仅快约 0.9%，Dojo 更慢；两路均关闭。channels-last 未通过 GPU 输出对照；只为策略保留动作梯度的 Q 写法与完整 FSDP 流程不兼容。2/4 个 CPU 线程和 NUMA 绑核均未得到可重复的额外收益。[第二批实测与撤回理由](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4fbe8b6fe697fed5b5d48030eef043de98041a3c/docs/dojo_rl/25_DSRL_ACCEL_V2_20261105.md) · [逐项参考实现](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4fbe8b6fe697fed5b5d48030eef043de98041a3c/tools/dsrl_accel_v2/sources.json)
- clean RLT 沿用冻结视觉前缀在第一阶段的特征缓存。另试的优化器组合，RT2 单次学习从 18.0 到 18.4 毫秒，Dojo 从 10.3 到 11.9 毫秒，两套正式参考配置均关闭该组合。[RLT 对照](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/dbf2e488f41ba9ffe1489b653d1f7a0f0e1ecd83/experiments/rt2-fastwam-switch-192/microbatch-resume/rlt-exploration.json)
- RT2 FastWAM GRPO 为减轻显存峰值，将学习微批从 2 调成 1，用梯度累积维持全局批量 1,024；每卡仍 16 环境、每轮仍 256 局。这个设置解决的是恢复训练的显存问题。Dojo GRPO 从 256 局改为 128 局则改变了更新频率，两版需要独立起跑比较。[FastWAM 配置依据](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/dbf2e488f41ba9ffe1489b653d1f7a0f0e1ecd83/experiments/rt2-fastwam-switch-192/microbatch-resume/README.md) · [Dojo 256 局设置](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/31260af2e07eca4f672a4d283b1d141f5cc8e9e6/experiments/dojo-pour-native-grpo-256/formal.yaml) · [128 局设置](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4762c5dd53825250003202d7b572e813acc5b874/experiments/dojo-pour-render-ab/formal.yaml)

## 分支速查

| 内容 | 大仓分支或固定版本 |
|---|---|
| 丢瓶子四阶段 GRPO、投瓶判定与当前计时 | `codex/dojo-bottle-stage-grpo-20261129` |
| 原生开局与 256 局设置；倒液体渲染对照 | `codex/dojo-pour-native-grpo-20261120`、`codex/dojo-pour128-ab-20261120` |
| DSRL / SAC 两批加速试验 | `codex/dojo-offpolicy-20261103` |
| RT2 RLT 并行参数、FastWAM GRPO 微批 | `codex/rt2-fastwam-microbatch-20261126` |
| EXPO CPU 回放缓存 | `codex/expo-replay-cache-20261008` |
| Filtered BC 整批 K、附录用逐轮数据 | `codex/teacher-eval-20261117` · [固定数据版本 4c2f865](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4c2f8658b3c209ec06ae628fad4f60f40ac61b27/research/full_batch_k_20261118/README.md) |
| EXPO 候选在卡间分摊，历史 B64 实测双卡可用 | `codex/expo-parallel-20261006` · [容量测试与正式恢复](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/0272e47d29b1486b398062bcf7f44224ae39cffe/docs/methods/expo-ft/PARALLEL_TRIAL_20261006.md) |
| 相邻的 π0.5 蒸馏项目，CPU 图像解码、预取及评估耗时调查 | `codex/dmd-alignment-speed-fql-smoke-20261026` · [阶段计时与待测方案](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/acbd2ee0d0a3ddfb95fc6e73ad78596327cc5610/docs/pi05_distillation/56_TRAINING_TIME_AND_SPEED_PLAN_20261026.md) |

[Dojo 丢瓶子的三路相机、动作、逐局评分和 Fabric 实测](DOJO_BOTTLE_FAST_EVAL.md)。

[5、6 卡每轮耗时与训练后相机对照](DOJO_BOTTLE_ROUND_TIMING.md)。

[第 49 轮训练与独评曲线、开局与物理耗时拆解](../../experiments/dojo-bottle-stage-grpo/process-scaling/nov30/anatomy/README.md)。

[关闭 cuRobo 预热与场景树的对照、三路画面和逐局结果](../../experiments/dojo-bottle-stage-grpo/process-scaling/planner-stage/README.md)。

[丢瓶子正式训练关闭关节路径规划器、开局稳定检查与整轮计时](../../experiments/dojo-bottle-stage-grpo/process-scaling/settle-planner/README.md)。

[Dojo 丢瓶子物理时间线、线程与主存实测、基线曲线](../../experiments/dojo-bottle-stage-grpo/process-scaling/baseline-review/README.md)。

[同一动作步内的重复投瓶几何判定](../../experiments/dojo-bottle-stage-grpo/process-scaling/reward-step-reuse/README.md)。

[Dojo 256 局正式采样的控制与速度写回优化](../../experiments/dojo-bottle-stage-grpo/process-scaling/training-control-velocity/README.md)。

[Dojo 256 局过夜训练曲线、整轮计时与 PhysX 显存实测](../../experiments/dojo-bottle-stage-grpo/process-scaling/dec01/README.md)。

[Dojo 丢瓶子：阶段完成用时、动作末写回与正式训练计时](../../experiments/dojo-bottle-stage-grpo/process-scaling/dec01/time-study/README.md)。

[Dojo 正式采样开局的相机、物理与布局分项计时](../../experiments/dojo-bottle-stage-grpo/process-scaling/dec01/space-speed/README.md)。
