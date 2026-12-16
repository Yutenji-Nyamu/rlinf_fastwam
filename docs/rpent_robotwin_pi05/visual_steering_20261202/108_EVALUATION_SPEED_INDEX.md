# 推理与仿真评测加速索引

- [抽屉三份槽 2 迭代、固定批量与权重归档](173_DRAWER_ITERATION.md) · [四模板耗时分解与静态背景实测](174_SIM_DECISIONS.md)

- [抽屉固定批量实评、接触与防推落](171_CABINET_CONTACT_AND_RECOVERY.md) · [跨种子测试与静态背景](172_WARM_AND_PLATE.md)

- [抽屉早期权重对照与 35 次失败](169_CABINET_FIXED_COMPARISON.md) · [性能模板采用与排除](170_TEMPLATE_DECISIONS.md)

- [回中五个接管现场](166_RECENTER_DECISIONS.md) · [冷启动与重复开销](167_TEMPLATE_STUDY.md) · [放瓶初值与相机干预](168_CAMERA_FORKS.md)

- [12 月 16 日 · 首图复用、分波与重置分叉](164_INITIAL_OBSERVATIONS.md) · [材质来源和策略敏感性](165_MATERIAL_POLICY.md)

- [12 月 15 日 · 四模板连续运行、相机排队与显存](162_RESIDENT_ROUNDS.md) · [跨场景机械臂与放瓶分区动作对照](163_SPATIALRT_SURFACES.md)

- [12 月 15 日晚 · 128 路采样、56 路复测与 96 路完整预热](160_CONCURRENCY_DIAGNOSIS.md) · [机械臂缺色与放瓶第 600 步](161_SPATIALRT_ROOT.md)

- [12 月 15 日 · 高并发与重置逐项测试](158_CAPACITY_RESET.md) · [双仿真器画面与策略对照](159_CAMERA_ALIGNMENT.md)

- [12 月 15 日 · 抽屉 64 路、放瓶 32 路与采样预热](156_SIM_CAPACITY.md) · [旧阴影、局部对照和放瓶闭环](157_DOJO_CONTACT.md) · [磁盘位置](122_STORAGE_LOCATIONS.md)

- [抽屉共享渲染与放瓶并发](153_SHARED_DISPLAY.md) · [放瓶相机实测](155_DOJO_HEAD.md) · [左手回中教师与训练](154_CABINET_RECENTER.md)

- [两波分别计时与重置分解](150_TWO_WAVES.md) · [抽屉和放瓶相机对照](151_SPATIALRT_TWIN.md)

- [按卡并发与重置计时](148_FULL_WIDTH.md) · [三相机误差定位、材料与去残影对照](149_SPATIALRT_PARITY.md)

- [当前四个仿真性能模板](146_SIMULATION_TEMPLATES.md) · [首帧耗时和 SpatialRT 深度遮挡验证](147_RESET_AND_RGBD.md)

- [两路抽屉和两路放瓶回放](144_SIMULATOR_REPLAY_RESULTS.md) · [真实连杆与三相机输入的 SpatialRT 对照](145_SPATIALRT_DOJO.md) · [测量表](sim-261214-comparison.json)

- [四路仿真加速 · RoboScope 与 SpatialRT 的接入顺序、正式评测和 GRPO 采集](142_SIMULATION_SPEED.md) · [Dojo 原生运行的分项计时](sim-261214-native-times.json)

- [抽屉阶段回归与纯 CPU 接触复演](134_CABINET_FAILURES.md) · 不占用训练显存，逐动作对齐原始评测

- [排序阶段切换时机 · 同权重三组整块对照](131_SORT_CHUNK_BOUNDARY.md) · [接触时序和抓取恢复](132_SORT_GRASP_PROPOSAL.md)

- [抽屉阶段与夹指接触](128_CABINET_CONTACT.md) · [排序回放和触点分析](130_SORT_CONTACTS.md)

- [排序完整回合的进程布局、判分与卡间补位](109_SORTING_SIMULATOR_TRIALS.md) · [逐物理步与动作块判成功](111_SORTING_SCORE_FREQUENCY.md)

尺寸排序裸评每卡 48 个场景、4 个仿真进程、每卡一个策略服务。先看完整 192 局，再按每 100 个动作和每次策略调用拆开。基座首组两波完成时间约 11.8 和 12.5 分钟，加上模型载入与交接约 25–26 分钟。

| 出现位置 | 重复工作与实测 | 本项目取舍 |
|---|---|---|
| 开局重置 | 原先先建一次场景取说明，再建同种子场景打分。改为复用专家预筛的说明，实际打分仍建立新场景。排序第一波首批返回从旧表 501 秒到新表 127 秒。柜子同种子同动作实测，开始用时 15.81 → 12.62 秒，两版均在第 263 步成功，抽取的三相机、逐步状态和动作哈希一致。 | 两任务都已接入，按各任务回执和环境版本生效。[排序对照](105_EVALUATION_AND_TRAINING_TIMING.md) · [柜子实测](../../../exports/visual-steering-1202/public/cabinet-reset-pair.json) |
| 每个动作、每只手的轨迹定时 | 策略一次给 50 步，仿真对每步的关节目标求可行的时间和速度。每 100 步，双臂约调用 TOPP 200 次，共约 40 秒。查已安装求解器的列表已改为每进程一次。新尝试只复用固定的关节上下限矩阵，保留每条路径的导数和插值。同一批 240 段路径、12 线程，结果逐值一致，完整求解 1.329 → 1.323 秒（约 0.5%，各轮波动更大）。 | 保留现用求解，不上线这项微调。现成跟踪进一步指向构造插值约束和多场景争用。[TOPPRA 公式及实现](https://hungpham2511.github.io/toppra/_modules/toppra/constraint/linear_joint_acceleration.html) · [四对实测](../../../exports/visual-steering-1202/public/size-layout-pairs.json) |
| 每个物理小步判断终局 | 100 个动作内约 8,600 次原生成功判断，计入约 22 秒。把三个块的位置比较改写为标量短路，9,659 组实际位置和 24 个边界一致，CPU 单次 4.99 → 0.25 微秒。整个函数还含位姿读取和并发等待。 | 排序已采用先查是否开爪、后算几何的等价实现，每个物理小步仍独立判定。[终局几何与完整执行](105_EVALUATION_AND_TRAINING_TIMING.md) |
| 场景就绪、模型推理和卡间等待 | 重新取观测两次约 5.3 秒，等模型两次约 1.5 秒。96 环境异步发请求，基座 2,833 次请求组成 2,007 批，中位批量 1、平均 1.41。前两波两卡完成时间分别相差 41、119 秒。 | 八组实测中独立补位最多省 0.85%，保留当前波次。模型批服务已共享；单纯凑大批还会让已就绪的场景等待。[生产批次和时间](../../../exports/visual-steering-1202/public/size-noise-timing-dec10.json) · [Isaac Lab 的分项测量](https://isaac-sim.github.io/IsaacLab/main/source/overview/reinforcement-learning/performance_benchmarks.html) |

## 深入到规划器内部

在同一组现场调用中，构造加速度约束累计 13.34 秒，其中 13.13 秒花在将约束换成插值形式，构造单位矩阵只占 0.0024 秒。随后用 240 段真实关节路径，固定总并发 12 路，轮换进程分配。1 进程 × 12 线程、2 × 6、4 × 3 的四次稳态中位为 1.376、0.675、0.333 秒，全部输出相同。该测量仅含规划器。48 场景完整回放详见本页顶部。正式方案保留 4 个仿真进程，每个进程另用 3 个纯 CPU 工作者处理双臂规划。[函数调用明细](../../../exports/visual-steering-1202/public/size-native-callees.json) · [分进程实测](../../../exports/visual-steering-1202/public/size-planner-concurrency.json)

## 从以前的实验复用什么

- **RT2 移罐进锅**。分成 4 个进程、每进程 12 场景，独评在相邻配置从 24.8 降到 12.1 分钟。当前已采用同一并发结构。下一步按规划器开销区别“加场景”和“换进程分配”。[历史加速索引](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/docs/performance/ACCELERATION_INDEX.md)
- **Dojo 投瓶**。同一动作步内阶段奖励和成功条件重复问同一瓶是否入桶。共用结果后，正式轮判分 104.7 → 65.8 秒，整轮 16:50 → 16:23。排序只有在同一物理状态重复读取时才适合这么做。[投瓶判分记录](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/docs/performance/ACCELERATION_INDEX.md)
- **Dojo 相机预热和验稳**。少取丢弃的预热画面在训练省约 78 秒，但首帧像素和闭环动作改变。跳过验稳让同动作成功从 17/32 变成 8/32。当前保留真正的打分建场、物理步和策略看到的帧，沿用已验证三相机与 50 步存图。[历史对照与原始材料](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/docs/performance/ACCELERATION_INDEX.md) · [当前适用条件](94_ACCELERATION_SCOPE_AND_MEASUREMENTS.md)

[训练加速索引](107_TRAINING_SPEED_INDEX.md) · [噪声和固定评测](106_EVAL_NOISE_AND_REPORTING.md)
