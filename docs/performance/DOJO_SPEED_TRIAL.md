# Dojo 丢瓶子 GRPO 的仿真加速实测

2026 年 11 月 29 日，深圳 1 机，两张 H100。每轮 128 局，每卡同时带 32 局，每个训练布局试 8 次。原生控制、四瓶成功判定、700 步上限和每 50 步一次的训练相机查询均沿用原设置。[聚合原始读数](DOJO_SPEED_TRIAL_DATA.json)

## 一轮花在哪里

前三个无独立评估的正式轮分别用了 **39.6、38.1、37.6 分钟**。取前四轮的八批训练采样，以每批最后完成的卡计时，折算每轮如下。第 2 轮另有正式独评，整轮 68.1 分钟，约多 30 分钟。之后每 10 轮独评一次，按这次测量摊到每轮约 3 分钟。

| 环节 | 每轮时间 | 优化判断 |
|---|---:|---|
| Isaac 推进物理 | 17.9 分钟 | 含求解、取回结果和 CPU 场景通知。优先试两个进程分担主线程工作。 |
| 重置布局、等场景稳定 | 5.8 分钟 | 两个小场景可以同时重置。下一步还能考虑跨批保留 Kit、关闭并重建场景。 |
| 逐动作任务和奖励判定 | 5.0 分钟 | 瓶子和桶的相对位置会变，物体自身的几何顶点可以复用。 |
| 训练时显式渲染 | 0.87 分钟 | 当前已经按动作块看图。独评仍采用原生逐步渲染。 |
| π0.5 推理 / 参数更新 | 22–28 秒 / 40–42 秒 | 即使把参数更新缩短一半，普通轮也只省约 20 秒。 |

上述为选定的操作，另有控制、进程启动和通信等时间。模型推理已在采样墙钟内。采样占无独评整轮的约 97%。第 5 轮在仿真交接时让两组独立对照先跑，整轮墙钟包含这段等待，性能基线取此前的普通轮。[首次并行检查与 RT2 分进程对照](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/1d6843b3caf08992ebdacda3a2a007cf463fd3c8/docs/performance/DOJO_PARALLELISM.md)

按这个时间账估算，物理耗时减少 20%，一轮就能省约 3.6 分钟。把模型推理时间砍半，只省约 11–14 秒。这是先查仿真的原因。

## 把每卡的 32 个环境分给两个仿真进程

每卡原来的 32 个场景已经一起推进物理，但读回结果、处理场景变化和逐局检查，在同一条主线程上花了不少时间。两个进程使其中一部分工作能同时占用两个 CPU 核，策略仍然可以一次看 32 局，训练的八局组也能完整地放入一个进程。本次在 H100 上实测了这项权衡。RoboScope 将模型和仿真独立扩展；另一份 Dojo 复现用一张 A100 同时跑四个渲染实例，吞吐反而下降。[RoboScope Kit](https://github.com/MINT-SJTU/RoboScope-Kit) · [Dojo 复现团队的并发实测](https://github.com/worv-ai/vla-evaluation-harness-public/blob/main/docs/reproductions/robodojo.md#integration-findings-validated-empirically)

| 同一组已执行动作，最多 400 步 | 1 进程 × 32 | 2 进程 × 16 |
|---|---:|---:|
| 从启动建场景到回放完成 | 11.18 分钟 | 6.73 分钟 |
| 分配相同动作及执行 | 7.56 分钟 | 3.97 分钟 |
| 其中物理步进，取较慢子进程 | 297.4 秒 | 149.4 秒 |
| 其中逐动作任务判定，取较慢子进程 | 55.4 秒 | 29.8 秒 |
| 同卡显存最高采样值，含驻留训练进程 | 36.4 GiB | 42.7 GiB |
| 实际执行的逐环境动作数 | 12,200 | 12,200 |
| 成功 / 测试局数 | 8 / 32 | 8 / 32 |

这次总耗时少 **39.8%**，包含建场景。两边使用 4 个真实布局，每个重复 8 局，指令、每局投到第几瓶、成败和执行步数全部一致。两个仿真进程实际同时处理动作 219.6 秒，占较短一方动作时间的 97.8%。交换两张卡后重放前 100 步，5、6 卡各自比较，动作耗时分别少 47%、52%。这些用时对应仿真回放，整轮 GRPO 还要收第二批、同步权重和更新模型。

**相机画面会略有变化。** 开局机器人关节状态相同，头部与腕部图像的平均绝对像素差分别约为 3.6 和 4.4（0–255，隔 8 像素取样）。固定原 π0.5 和逐局噪声，首个 50 步动作块中 12 个关节的均方根差为 0.017 弧度，约 1°。同图更换噪声为 0.096 弧度。判断任务表现还需要让模型在两边各自的新画面上连续做决策。

## 让 π0.5 自己完成整局之后

同一冻结策略、同一组逐次噪声，32 个不同的测试布局和指令逐一配对。两边都走训练时的相机节奏，分别看自己当时的图像。模型按整卡 32 局成批决策，每 50 步看一次。最多执行 700 步。

| 32 个独立布局 | 1 进程 × 32 | 2 进程 × 16 |
|---|---:|---:|
| 启动到最后一局结束 | 18.49 分钟 | 11.22 分钟 |
| 重置后模型决策与环境执行 | 14.77 分钟 | 7.70 分钟 |
| 其中模型推理 | 10.56 秒 | 10.51 秒 |
| 完整成功 | 14/32 | 19/32 |
| 平均投进瓶数（满分四瓶） | 3.22 | 3.28 |
| 实际动作数 | 20,872 | 19,061 |

总耗时少 **39.3%**。双进程有更多局提前结束，固定动作实验在相同工作量下仍省 39.8%，两组结果相互印证。含额外测试策略和驻留正式训练模型，闭环对照最高显存采样值分别为 58.0 和 66.2 GiB。

若两批正式采样都能省 39%、训练更新等部分按旧速度，**普通轮预计 23–25 分钟**，原来为 38–40 分钟。这是按两批采样占比推算，真正的 128 局参数更新轮还需直接计时。独评沿用原设置，另行计时。

配对后有 8 个布局两边都成功，7 个都失败，6 个仅单进程成功，11 个仅双进程成功。新增的 11 个成功里，9 个布局在单进程时停在第三瓶。反向变化的 6 个里，有 3 个在双进程时只投进一至两瓶。这解释了为什么多成功 5 局，平均投瓶数却只增加 0.06。两边权重相同，17 个布局的成败发生变化。**建议把 2×16 作为新训练的采样设置**，从原始 π0.5 建独立曲线，独评继续使用原来的 1×32 设置。当前四阶段训练沿用 1×32，两项对照单独保存，均未用于更新权重。[逐布局记录与分项计时](DOJO_SPEED_TRIAL_DATA.json) · [复测脚本和使用方法](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/dojo-bottle-stage-grpo-20261129/experiments/dojo-bottle-stage-grpo/simulator-speed)

![普通训练轮分项耗时、两种仿真布局的端到端时间](dojo_speed.svg)

## 物理为什么耗时

在服务器实际安装的 PhysX 路径中，先提交物理求解，再取回结果。一次 5 个机器人动作、50 个物理步的 CPU 性能记录中，取回结果共 3.61 秒，两个处理场景变化的回调合计 **1.00 秒**。另一次独立 CUDA 记录覆盖 30 个物理步，墙钟 2.39 秒，其中所捕获的 CUDA 工作在这些时间段内合并后占 0.080 秒。记录里能看到 TGS 接触求解算子。两份记录来自不同时间窗，余下时间还可能有原生同步和未归属工作。

当前运行每步将姿态和速度写回 USD 场景，Fabric 关闭。NVIDIA 建议使用 Fabric 分发物理结果，Isaac Lab 的论文也指出频繁读写 USD 会消耗大量时间。下一项可以在相同动作下测试官方 Fabric 路径，同时核对物体位姿、三路相机、投瓶数、结束步和耗时。Dojo 判定里的部分物体直接读物理位姿，另一些从场景接口取状态，两条路径都值得实测。[NVIDIA 性能指南](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.0/dev_guide/guides/physics-performance.html#render-transforms-in-runtime-fabric) · [官方数据更新说明](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/108.1/dev_guide/simulation_control/simulation_control.html) · [Isaac Lab 论文](https://d1qx31qr3h6wln.cloudfront.net/publications/Isaac%20Lab%2C%20A%20GPU-Accelerated%20Simulation%20Framework%20for%20Multi-Modal%20Robot%20Learning.pdf)

## 缓存瓶子自身的形状

原函数每次检查投瓶，都会复制瓶子或桶的整份元数据，再从里面取几何顶点。新实现每次重置后读一次静态顶点，每个动作仍重新读取位置、旋转和投影，使用原生阈值和包含关系。柔性物体和缺少静态顶点的物体继续走原读取路径。在 1,544 次真实姿态配对中有 40 次判为入桶，两版逐次一致。计时从 1.758 秒降至 1.231 秒，**单次判定累计省 30%**。按正式批次中的判定次数折算，约省 1 分钟/轮；这是估算。[Dojo 几何读取](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/scene_manager/layout_manager.py) · [ManiSkill 刚体几何缓存实践](https://maniskill.readthedocs.io/en/latest/user_guide/tutorials/custom_tasks/advanced.html#getting-collision-shapes-bounding-boxes)

本次配对的两边都已经复用同一次判定中的几何投影，30% 是在这个版本上测得的额外局部收益。训练配置用 `cache_static_bottle_boxes` 控制。在部署的原生输出上级目录创建 `geometry-no-static-cache`，下一次建场景即恢复之前的读取方式。独立评估仍走原评估配置。

正式训练已在两卡各完成一批缓存开启的采样，每卡 32 局。按每 1,000 个实际机器人动作折算，5 卡的全部任务判定用时由此前七批合计的 **6.32 秒降到 4.77 秒**，6 卡由 **6.56 秒降到 4.15 秒**。训练布局与动作按策略自然采样，包含工作量波动；上面的同姿态配对专门测量了缓存本身的影响。

17:08，两卡完成第 5 轮正式更新，写出完整检查点和两个策略分片。性能试验已释放两卡，临时测试入口已恢复。

## 其他候选的优先级

1. **跨批复用 Kit。** 原生重置约占每轮六分钟，包含场景沉降和相机预热。启动新进程另有开销。可在同一线程关闭旧场景后创建新场景，测量相同布局的稳定性、耗时和显存变化。外部 Dojo 团队在 H100 上同一进程连续重置了 35 次，也记录了直接软重置带来的资源泄漏。他们使用的是其他任务。[Dojo 原生初始化](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/src/eval_client/eval_env.py) · [复现记录](https://github.com/worv-ai/vla-evaluation-harness-public/blob/main/docs/reproductions/robodojo.md#integration-findings-validated-empirically)
2. **线程数、关节状态读取、渲染。** RoboScope 提供物理线程数和关节读取复用开关。移植过的两次 getter 在本机短测结果一致，折合当前插值入口每轮约省 3 秒。当前训练渲染本身不到一分钟。后续优先把实验时间花在物理结果回写和重置。[RoboScope 控制实现](https://github.com/MINT-SJTU/RoboScope-Kit/blob/30158a77ae222701f5c31c327ebdc5085281b6fa/benchmarks/robodojo/patches/control-state.patch) · [Isaac Sim 5.1 调优手册](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/reference_material/sim_performance_optimization_handbook.html)
3. **让先结束的环境提前接新局，或让模型与环境流水执行。** 早期实测中，采样时约 94% 的环境槽仍在执行有效动作。提前补位能改善少数局等待末尾的时间，须保留八局布局组与对应的策略版本。RLinf 支持重叠推理与仿真；本任务单轮推理只有 22–28 秒，其直接收益小于改进仿真主线程。若以后长短差异较大的任务同时采样，这个排序会变化。[ManiSkill 局部重置](https://maniskill.readthedocs.io/en/latest/user_guide/tutorials/custom_tasks/intro.html) · [RLinf 训练流水线](https://rlinf.readthedocs.io/en/latest/rst_source/guides/training_pipeline.html)
