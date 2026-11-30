# Dojo 丢瓶子的并发、相机与一轮训练的耗时

[开局相机预热 40 次与 10 次对照、300/100 步计时、物理热点](../../experiments/dojo-bottle-stage-grpo/process-scaling/camera-warmup/README.md)。

## 训练和独评各跑多少局

“4×8”指一张卡上开 4 个仿真进程，每个进程同时推进 8 局。训练每轮要 128 局，两卡同时跑 64 局，跑两批。每个八局组用同一布局、独立动作噪声，供 GRPO 在组内比较。

独评共 32 个固定布局，每个布局只评一次。两卡各分 16 局，每卡开 2 个同样大小的进程，一批就够。进程里的 8 局此时是 8 个不同布局。每进程 8 局来自本机速度和显存的折中。32 局训练回放从每卡 2 个进程增加到 4 个，执行时间从 113–121 秒降到 66–69 秒。再加到 5 个用 66 秒，峰值显存从约 62 增至 73 GiB。[进程数对照](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/docs/performance/DOJO_BOTTLE_SPEED.md)

独评的另一个选项是每卡 4 个进程、每进程只跑 4 局。这会多启动两个仿真和渲染器，目前没有同口径实测。独立 Dojo 复现也观察到，同卡增加渲染进程在某些配置下反而拖慢整批。训练和独评以各自的实际布局数、渲染开销及墙钟来选并发。[独立 Dojo 并发实录](https://github.com/worv-ai/vla-evaluation-harness-public/blob/main/docs/reproductions/robodojo.md#integration-findings-validated-empirically)

## 少画中间帧究竟改了什么

两版策略都在第 0、50、100……步看三路图。这里有两层加速。第一层，中间 49 帧照常画，省掉把图片读回 Python、拼成观测的工作；正式独评用到这一层。第二层，中间 49 帧连渲染也省掉；训练采用这一层。两边仍逐动作运行物理、控制和投瓶判定，在第 50 步都交付新画面。像素会受此前渲染过程影响。Dojo 的相机同步会等新帧交付；NVIDIA 也针对渲染的时间历史提供了原地多画子帧的办法。本机具体由哪一项渲染机制主导仍待分辨。[Dojo 相机同步](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/camera_manager/capture/render_sync.py) · [NVIDIA 关于时间伪影与子帧的说明](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/replicator_tutorials/tutorial_replicator_getting_started.html#rt-subframes)

相同动作重放了 4 个布局。第 0、50、100、150、200 步两版记录的机器人状态、四个瓶子和桶的位置与朝向逐数一致。固定模型、关节输入、指令和噪声，只替换中途四次查询的三路图，未来 50 步的 12 个关节预测均方根差中位数为 1.46°。逐步版自己重复运行是 0.20°。头、左腕、右腕的平均绝对像素差中位数分别为 4.55、6.82、3.71，像素范围 0–255。[逐例图像与动作](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/docs/performance/DOJO_BOTTLE_FAST_EVAL.md)

**停在原地补画三帧也试过。** 这次用保存的原始 RGB 和动作重算，把逐步版第 200 步作为固定目标。此刻两版关节输入完全相同，补画期间瓶子和机器人都静止。快速版原图的关节预测差中位数为 1.01°，补画三次后为 1.69°，四个布局都离目标更远。若要继续缩小相机差异，更值得测试在最后几步实际运动时提前恢复渲染。该方案尚无速度或成功率实测。

## 同一训练后模型的结果

取第 10 轮同一份完整权重，两种渲染各评固定的 32 个布局。两批交换显卡，各布局的指令和噪声相同。逐局核对过训练前后四份布局记录和指令，训练后两边都使用原生几何判定。

| 同设置比较 | 原始 π0.5 | 第 10 轮 | 原来失败变成功 / 原来成功变失败 | 第 10 轮每 16 局平均耗时 |
|---|---:|---:|---:|---:|
| 每步渲染 | 18/32 | 13/32 | 2 / 7 | 14.2 分钟 |
| 查询时渲染 | 13/32 | 15/32 | 6 / 4 | 6.7 分钟 |

这批数据上，换评估口径会改变训练前后差值的方向。两种渲染在第 10 轮有 16 个布局的成败不同，训练采样采用快版，正式评估维持逐步渲染。原始模型的快速对照还缓存了瓶、桶的固定形状，该实现曾通过 1,544 个同姿态判定对照。表中四项统一使用独立测试脚本的固定噪声，训练前后可在同一行比较。这次对照只用了一个训练后检查点。训练日志里的常规独评另行记录。

让策略实际操作后，画面和动作的差异会累积。前后两批各 16 局，开局预测关节差中位数是 0.12° 和 0.15°，到第 50 步是 1.66° 和 1.89°，到第 300 步是 34.63° 和 32.63°。后两个时刻已包含此前不同动作造成的状态变化。单独换图的影响看上一节。[逐布局结果、成对变化与动作记录](../../experiments/dojo-bottle-stage-grpo/process-scaling/nov30/render-comparison.json)

## 普通轮的时间用在哪里

11 月 30 日核对正式入口后，确认第 20、30 轮独评仍是每卡一个 32 槽进程，各计分 16 局，两次分别用了 30.9、31.1 分钟。当晚已保存第 10 轮完整权重，但旧启动器漏接配对评估，独评设置此前只写入了新模板。已修正实际启动入口，第 39 轮保存后补完配对测试，原训练从第 39 轮接回。

**第 40 轮已写完完整检查点，训练 28/128，独评 19/32。** 两卡的实际独评记录均为 2 个 8 局进程、逐动作渲染，分别成功 10/16、9/16。整次独评用了 **14.1 分钟**，这一轮连训练合计 **30.9 分钟**。旧两次和新一次按正式日志的同一计时字段取数，使用不同轮次的权重。独评每 10 轮一次，按近期普通轮速度摊算，每轮平均约 18.2 分钟。第 41 轮已按每卡 4×8 开始采样。[独评耗时和逐卡结果](../../experiments/dojo-bottle-stage-grpo/process-scaling/nov30/render-comparison.json)

深圳 1 机 5、6 卡，第 31–38 轮共 1,024 局，每轮 128 局。取两卡同期运行的墙钟时间，每批以较晚完成的卡代表关键路径，进程内耗时沿用最慢动作分支的计时。8 轮平均 **16.74 分钟**，范围 16.56–16.89 分钟，其中采样 15.44 分钟。同设置单进程每卡 32 局的旧实验，三个普通轮中位数为 37.9 分钟。[分进程实测](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/docs/performance/DOJO_BOTTLE_SPEED.md)

| 工作 | 每轮分钟 | 占比 | 测到的内容 |
|---|---:|---:|---|
| 物理步进 | 6.03 | 36.0% | 每个动作算 10 个物理小步，包含取回物理结果和更新场景 |
| 摆场景、检查静置和预热相机 | 3.77 | 22.5% | 两批重置的实际等待时间 |
| 启动仿真、等到开始重置 | 1.41 | 8.4% | 两批合计 |
| 动作控制和逐步判分 | 2.42 | 14.4% | 控制等动作调用余项 1.45 分，投瓶等判定 0.96 分 |
| 训练采样渲染、模型推理、参数更新 | 1.38 | 8.2% | 分别为 20、22、41 秒 |
| 其余 | 1.73 | 10.4% | 含物理数据写入和读取、通信、同步、轮末收尾及未单独计时的工作 |

按实测占比折算，物理步进用时少 10% 约省 36 秒，开局用时少 10% 约省 31 秒，参数更新速度翻倍约省 20 秒。

8 轮共 128 个八局组，每组至少有一局用满 700 步。早结束留下的空槽占 5.95%，两张卡每批完成时刻的差距中位数为 5.9 秒。动态补位能缩短多少墙钟时间，要看物理和模型是否能提前完成整批工作。128 次分进程重置全部首试通过，单次中位数 111 秒，开局时间主要花在正常流程。精简输入和复算脚本见[逐批数据](../../experiments/dojo-bottle-stage-grpo/process-scaling/nov30/timing-input.json)和[按墙钟汇总的实现](../../experiments/dojo-bottle-stage-grpo/process-scaling/nov30/analyze_rounds.py)。

## 下一步怎么排

1. **先试关闭关节策略用不到的运动规划器。** 一张卡上一个 8 局进程启动时，14 次主线程采样中有连续 4 次在预热 cuRobo，包括逆运动学、轨迹优化和备用模式。每批都新建进程。此任务的 π0.5 直接输出双臂关节目标，Dojo 关节控制分支直接使用该目标。RoboDojo 为每个机器人提供 `need_planner` 开关，双 X5 原配置采用默认开启。独立 Dojo 接入也报告，关节动作可以直接执行。第一项短测只改这个开关，用同布局、同动作核对开局时间和峰值显存，再核对机器人、瓶子、三路画面、相同噪声下的预测动作与投瓶步数。采样证实了预热确实在跑，具体节省量待实测。[实训启动采样](../../experiments/dojo-bottle-stage-grpo/process-scaling/nov30/planner-startup.json) · [Dojo 原生开关](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/robot_manager/robot_manager.py#L42-L60) · [关节动作实现](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/src/eval_client/eval_env.py) · [独立 Dojo 接入记录](https://github.com/worv-ai/vla-evaluation-harness-public/blob/main/docs/reproductions/robodojo.md#integration-findings-validated-empirically)
2. **把 6 分钟物理步进拆成求解、取回结果、通知场景。** 旧版测过 50 个物理步，取回结果用了 3.61 秒，其中约 1 秒在处理场景变化通知。独评的一次 2 秒采样中，每个进程都有 410 个线程，却只实际用了约 0.71–1.08 个 CPU 核，主线程等待分配 CPU 的时间接近零。这能说明在那两秒里，线程多与抢不到 CPU 是两回事。下一步用 NVIDIA Tracy 看训练四进程的同一段动作。若大量时间花在可运行线程排队，再比较每进程的线程数；若主要等待 GPU 返回，则直接看对应物理核和回调。曾试过 Fabric 同步，200 步从约 63 秒降到 30 秒，但同动作下有瓶子偏移 15.5 厘米，冻结策略成功数从 13/32 到 9/32。[独评调度取样](../../experiments/dojo-bottle-stage-grpo/process-scaling/nov30/eval-scheduler-sample.json) · [NVIDIA 线程设置](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/reference_material/sim_performance_optimization_handbook.html#cpu-thread-count-optimizations) · [PhysX 指南](https://nvidia-omniverse.github.io/PhysX/physx/5.1.1/docs/BestPractices.html) · [Tracy 剖析](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/utilities/debugging/profiling_performance.html)
3. **开局稳定检查尝试批量读取位姿。** Dojo 在开局走 300 个物理步，逐物体读位置和朝向，确认布局稳定。Isaac Lab 支持用刚体视图读一批对象。先分开计时物理步和逐物体读取，再让两套读法同时观察同一场景，核对姿态和通过的布局。40 次相机预热读图和观测组装在此前短测合计仅 0.29–0.33 秒。[Dojo 稳定检查](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/scene_manager/layout_manager.py) · [Isaac Lab 刚体视图](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/assets/rigid_object/rigid_object_data.py) · [ManiSkill3 的批量仿真](https://arxiv.org/abs/2410.00425)

另有三种选择，按目前的实测开销放在后面。

- **两批共用仿真程序，每批照常重建场景。** 如果只省第二次启动，量级约 42 秒。独立 Dojo 接入在同一线程销毁并重建环境，曾遇到只做软重置导致相机资源泄漏。可验证连续几批的时间、显存、首帧、布局和判定。[独立复现实录](https://github.com/worv-ai/vla-evaluation-harness-public/blob/main/docs/reproductions/robodojo.md#integration-findings-validated-empirically) · [RoboScope 的仿真与模型并发](https://github.com/MINT-SJTU/RoboScope-Kit)

- **让重置与模型更新同时进行。** RLinf 已有 `runner.overlap_env_bootstrap`，当前关闭。本次训练环境关闭了 offload，满足框架启用条件。由于更新只有 41 秒，即使完全重叠，普通轮的上限也约为 41 秒（4.1%）。实际代码先缓存下轮训练的第一份观测，再进入可能发生的独评；本接入在同卡共用一个训练／独评仿真服务。因此需要先验证跨独评时，缓存的首帧还能与当前场景对应。这个开关排在直接压缩开局耗时之后。[RLinf 配置说明](https://rlinf.readthedocs.io/en/latest/rst_source/guides/embodiment_config.html) · [框架实现](https://github.com/RLinf/RLinf/blob/main/rlinf/runners/embodied_runner.py)
- **缩短每局步数。** 这 1,024 局中有 263 局完整成功，85 局在第 600 步以后才成功，最晚到第 700 步。若把上限从 700 改成 600，按本次已有轨迹，相当于丢掉约三分之一的成功样本。保留现有动作预算，优先加快每一步。

[第 49 轮训练与独评曲线、开局与物理耗时拆解](../../experiments/dojo-bottle-stage-grpo/process-scaling/nov30/anatomy/README.md)。

[丢瓶子正式训练关闭关节路径规划器、开局稳定检查与整轮计时](../../experiments/dojo-bottle-stage-grpo/process-scaling/settle-planner/README.md)。
