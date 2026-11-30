# Dojo 丢瓶子 GRPO · 开局相机预热

**已用于正式训练。第 62 → 63 轮，由首批仿真启动计至完整检查点，15 分 50 秒 → 14 分 32 秒，少 78 秒（8.2%）。** 两批开局本身从 230 秒降到 136 秒，省 94 秒。固定布局短测预估省 96 秒。第 63 轮完成 128 局、参数更新和存盘，两个批次均确认每卡四个进程使用新设置。最近一次固定独评为切换前的第 60 轮 21/32。[正式两批计时与恢复点](rounds.json)

训练采样把开局相机预热从 40 次降到 10 次，独立评估沿用官方 40 次。每轮采 128 局，5、6 卡各带 32 局，同时跑两批。原生开局在验稳后再走 200 个物理步，期间每 5 步等待三路相机交付画面并取回观测。这里的观测随即丢弃。训练现每 20 步做一次，模型作出首个动作前仍等一份新观测。官方的 300 步验稳、200 步预热、任务判定及动作执行节奏均沿用原值。[Dojo 开局和模型首帧](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/src/eval_client/eval_env.py) · [相机如何等待新帧](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/camera_manager/capture/render_sync.py) · [Isaac Lab 重置后的重渲染设置](https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.envs.html)

## 两卡交叉对照

同卡先后运行两种设置，另一张卡交换顺序。两版使用相同的 32 个布局、冻结的 π0.5 和逐布局噪声。固定动作回放检验物理和判分。另作 32 局自主执行，模型每 50 个动作重新看图。直接动作对照使用同一布局、机器人状态及噪声。[逐局记录](paired-episodes.json) · [首帧数值](first-cameras.json) · [汇总](comparison.json)

| 实测项 | 预热 40 次 | 预热 10 次 |
|---|---:|---:|
| 每批重置，GPU 5 / GPU 6 | 117.1 / 115.7 秒 | 69.0 / 68.8 秒 |
| 每个进程等待中间画面交付，中位数 | 57.9 秒 | 12.3 秒 |
| 组装和读取中间观测，中位数 | 0.56 秒 | 0.15 秒 |
| 最后等模型首帧，中位数 | 1.09 秒 | 0.99 秒 |
| 固定动作成功 / 平均瓶数 | 17/32 · 3.47 | 17/32 · 3.47 |
| 模型自主执行成功 / 平均瓶数 | 13/32 · 3.22 | 16/32 · 3.31 |

两版固定动作的 32 局逐瓶入桶时刻、成功标记及结束步逐一相同。固定状态和噪声，三路首帧的平均绝对像素差中位数分别为 3.95、3.38、3.88（0–255），首个动作块的关节均方根差中位数 0.52°，最大 5.25°。与之前保存的原版比较，原版复跑的动作差中位数 0.16°。自主执行时 8 局转胜、5 局转败。这组结果支持训练侧采用，独评保留原始视觉条件以便与历史比较。[三路首帧及六倍差值](first-frames.png) · [每次重置计时](shard-timings.json)

验稳单批约 8.7 秒，最后 100 步约 3.0 秒，已经计在 8.7 秒之内。最后 100 步的额外严格比较只用 0.066 秒。两批折算为约 17.4、6.0、0.13 秒，占改动前约 16 分钟一轮的 1.8%、0.6%、0.014%。前次跳过验稳，固定动作成功从 17/32 降到 8/32。保留这段接触和落稳过程。本次所省的时间来自其后的相机等待。[官方验稳循环](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/scene_manager/layout_manager.py#L598-L632) · [上轮缩短验稳的对照](../settle-planner/README.md)

## 接下来优先看哪里

| 正式普通轮 | 第 62 轮 · 40 次 | 第 63 轮 · 10 次 | 第 63 轮占比 |
|---|---:|---:|---:|
| 推进物理并取回结果 | 6:00 | 6:27 | 44% |
| 下发控制与逐步判分 | 2:34 | 2:27 | 17% |
| 布置场景、验稳、相机预热 | 3:50 | 2:16 | 16% |
| 启动仿真进程 | 0:41 | 0:41 | 5% |
| 执行时渲染、取观测 | 0:18 | 0:18 | 2% |
| 推理、更新、保存及其余交接 | 2:28 | 2:22 | 16% |

两轮都采两批，每批按较晚结束的卡计入。第 62 轮实际执行 82,373 个动作、成功 41/128，第 63 轮执行 85,137 个动作、成功 27/128。正式轮布局和动作数随采样变化。相机本身的收益取上面的同布局交叉对照，两轮的总时间则反映实际训练体验。两轮都未安排独立评估。15:50、14:32 均采用相同的仿真启动至存盘口径，诊断插队与重新载入训练器的时间单列。

1. **物理步进。** 改动前最近 46 个有记录的单卡训练批次，全部有局跑足 700 个动作。每个动作拆成 10 个物理步，两批共约 14,000 个串行物理步。沿最长执行路径每步节省 1 毫秒，一轮约省 14 秒。四次各取 5 个动作，取回 50 次物理结果用了 1.02–1.05 秒，包含约 0.15 秒的场景变化通知。建议先用 NVIDIA Tracy 看求解、CPU 通知和多进程争用，再用固定动作比较 Kit 工作线程上限 32 与 16。两卡共八个仿真进程，线程上限是待测变量。[物理与控制采样](physics-profile.json) · [NVIDIA 线程设置](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/reference_material/sim_performance_optimization_handbook.html#cpu-thread-count-optimizations) · [Tracy](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/utilities/debugging/profiling_performance.html)
2. **控制器读取夹爪。** 一个八场景进程跑 5 个动作，调用夹爪开度读取 3,360 次，用 0.29–0.30 秒。当前接口每次克隆关节张量、取所需场景，再复制回 CPU。一个物理小步内，补齐命令与记录命令可以共享同一个实际开度。下一步直接比较下发的关节与夹爪目标，并测整批控制耗时。Isaac Lab 的关节状态已按仿真时间戳缓存，Dojo 上层仍会重复复制。[Dojo 控制队列](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/robot_manager/control_manager.py) · [Dojo 关节读取](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/robot_manager/robot_manager.py#L172-L185) · [Isaac Lab 实现](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/assets/articulation/articulation_data.py#L646-L653)

3. **剩余开局时间。** 10 次中间取帧共等约 12 秒/批，预热图像读回共 0.15 秒/批。继续优化这两项，理论上限约 25 秒/轮。另有加载 8 个布局约 8 秒/批（上一轮同版本分项实测），可继续拆出读布局文件和真正摆物体各占多少。[开局细分](../settle-planner/reset-parts.json) · [已试过的物理同步和视觉效果](../../../../docs/performance/DOJO_BOTTLE_FAST_EVAL.md)

训练配置为 `train_reset_camera_stride=20`。去掉该键或将其改为 5，下批新建仿真进程即恢复官方节奏。归档中提供[生效配置](../native-overrides.json)、[原生适配器](../../../../tools/dojo_grpo/native_entry.py)、[预热函数](../../../../tools/dojo_grpo/camera_warmup.py)和[复算脚本](summarize.py)。

下载本目录后，运行 `python summarize.py .` 可用逐局记录复算两个成功率和每瓶结束时刻的一致性。运行 `python contact_sheet.py .` 可用随附的两组首帧重画对照。
