# RoboTwin 与 RoboDojo 的仿真加速实验

2026-12-14 · [实验与结果索引](00_INDEX.md) · [独评加速索引](108_EVALUATION_SPEED_INDEX.md) · [SFT 加速索引](107_TRAINING_SPEED_INDEX.md) · [四路排程](../../../exports/visual-steering-1202/ops/sim_trial_queue.py)

**当前状态**　深圳 1 机 5、6 卡已登记首轮回放。重抓槽 2 的 50,000、46,500、45,000 步各有 192 局完整回执后，先测积木排序，再测放瓶入桶，结束后接回普通抓取槽 2 的 27,000 步。训练和计分进程沿用原配置。CPU 已检查排程、入口、动作维度、显卡映射和预热计数。以下新方案等待实机计时。

## 首轮怎么测

一次决策固定给出 50 个双臂动作。独评看一个策略能否完成任务。GRPO 同一场景成组采样，按组内回报差异更新策略。首轮比较仿真部分，回放没有参数更新。两条路径各自固定在同一张卡，对照原版、单项变化和再跑一次原版。

| 入口 | 动作与场景 | 一次只改一项 |
|---|---|---|
| T-E · RoboTwin 独评，5 卡 | 冻结排序表前 12 个种子 0、2–12，每局用基座实录第一块，逐动作调用 `take_action`。一个正式仿真进程附三个 CPU 规划子进程 | 每个物理小步同一实体只补偿一次。另一轮仅推迟小步中的画面同步 |
| T-G · RoboTwin GRPO 环境，6 卡 | 排序种子 0，原始 π0.5 对同一帧用八份固定噪声生成八条 H50 动作，经 `sub.step → gen_sparse_reward_data` 整块执行 | 补偿、延后同步分开测。保留整条轨迹的求解和原生奖励。这里用冻结策略生成负载，学习时的探索、优势和更新留给整轮 |
| D-E · RoboDojo 独评，5 卡 | 放瓶入桶布局 0、2、9、11，旧固定回放每局 200 拍。逐拍画图，0、50、100、150、200 拍核对三相机 | 仅指定 RoboScope 原版 `roboscope.headless.exact.kit`。不改变传感器、相机时序和判分 |
| D-G · RoboDojo GRPO 环境，6 卡 | 布局 102、106 各 8 局，用这两个布局的历史开局图、关节和指令，按布局和成员生成固定噪声，冻结原策略生成首块 | 一轮只关闭前 198 次预热的内置渲染，最后两次恢复。一轮只移动 10 次显式传感器采集到预热末尾。均保留 200 次预热、10 次静态绘制和稳定检查 |

**为什么分开测。** RoboTwin 在两臂四次写目标时可能重复算八次重力和运动补偿。物理尚未推进时相同手臂的状态相同，推进一次就要重新算。另一个开销是把新的物理位姿同步给画面，和真正取图是两道工序。实验仅跳过物理小步内的同步，开头、结尾和真正取图时照常同步，限 clean、无视频、无界面、无随机灯光。仍逐物理步判成功。

Dojo 的启动器虽带 headless，实际源码在打开相机时选择 `isaaclab.python.kit`。本机同时把默认视口标为关闭，仍加载完整应用依赖。比较应用配置带来的启动、显存、绘制差异，不能预先认定有多画的一帧。训练重置的显式相机读图与仿真内部按间隔绘制也不同，故分两轮。历史容量压力测试曾将另外八个布局的动作复制两次。本轮只读取 102、106 两组对应的原始图像和状态，重新生成动作。

## 依据与优先级

### RoboTwin

- [排序的进程试验](109_SORTING_SIMULATOR_TRIALS.md)中，旧配置每 100 动作，双臂速度规划约 40 秒，逐小步判分约 22 秒，两次取图约 5.3 秒，模型约 1.5 秒。排序现有配置复用预筛记录，保留求解器探测缓存、开爪短路、按决策保存三相机。12 局单进程增配三个纯 CPU 规划子进程后 537.66 → 448.77 秒。48 局判分优化从 824.4 → 755.7 秒。两组基线不同。
- 同样 48 局，4×12 → 6×8 从 755.7 降到 522.5 秒。但需要再多 6,747 MiB，正式带模型时峰值只余 2,741 MiB。下一项用 [RoboScope 集中原生渲染](https://github.com/MINT-SJTU/RoboScope-Kit/blob/3effeff4cd97e01f4f7d05692639adbb3631ca1e/benchmarks/robotwin/CENTRAL_RENDER.md)测四进程同并发能释放多少，再带模型测六进程。两卡提前补位的历史上限仅 0.85%。[降低判分频率](111_SORTING_SCORE_FREQUENCY.md)使第 77 局首次判成功从 354 拖到 600，保留逐物理步判分。
- 在线 GRPO 原配置 64 个训练环境、G=8、4 次采样。整块只需为两臂各求一次路径，先量实际规划、等待和仿真执行。历史移罐入锅 **RLT** 4×12 后采样中位 18.8 → 10.0 分钟、独评 24.8 → 12.1 分钟，支持测试分进程。GRPO 需要独立计时。[RLinf 环境入口](https://github.com/RLinf/RLinf/blob/5f0fa979a9da2e75e73cc0f50c112f6ab8528954/rlinf/envs/sim/robotwin/robotwin_env.py#L401-L427)

### RoboDojo

[12 月 4 日终局奖励版实测汇总](sim-261214-native-times.json)。每个仿真进程单独取中位数，再列不同进程的范围。并发进程不能相加。物理求解已计入物理总时间。

| 负载 | 较费时的部分，秒 | 再拆一层 |
|---|---|---|
| 独评，4 个进程各 3 波 | 渲染 432–439，物理 200–207，重置 72–74，判分 32–39 | 物理中的引擎推进 194–202，写入约 4。三相机历史影响动作，旧逐拍绘制 18/32，减为仅查询绘制 13/32，13 局胜负互换 |
| 采样，8 个进程各 21 波 | 重置 111–113，物理 107–113，判分 57–66，执行渲染 27–31 | 物理中的引擎推进 99–105，写入 4.9，更新 1.5。先拆开预热渲染，再追引擎内部的计算与等待 |

另看 **12 月 1 日阶段奖励版** 第 11 轮，完整 256 局 983.13 秒。两批重置 239.32，物理 236.28，学习更新 129.49，其他采样 122.14，控制 82.90，执行渲染 65.86，奖励 65.78，启动 41.35。重置和物理合计 48.4%。单独拆过一次 114.6 秒的重置，静态绘制 37.1 秒，显式相机预热 27 秒，稳定检查约 15.4 秒。只把显式取帧从 10 减到 5，实测仅省 3.6–3.9 秒。保留 Kit 进程曾省约 74 秒，但出现同状态换图动作差异，未沿用。

现有训练已跳过不需要的 cuRobo 预热，收小 PhysX 缓冲，复用双臂关节状态，动作末写回位姿，静态包围盒复用，每次策略查询时取图。阶段奖励版共用当步投瓶结果后，判分从 105 降到 66 秒。终局版只算终局奖励。下一步先区分 GPU 真正求解、CPU 等待与场景写回，已有写回节省不重复计入。[NVIDIA 分析指南](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/utilities/debugging/profiling_performance.html) · [历史试验索引](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/docs/performance/ACCELERATION_INDEX.md)

### 其他已试方向

| 来源 | 可沿用什么 |
|---|---|
| SAC、RLT、EXPO、Filtered BC | 计时拆分、批量回传指标、冻结输入复用、成组请求可以借。SAC 的 10 个 Q 合并、数据回放镜像不对应 π0.5 在线采集。历史 GPU 回放镜像和 RLT 优化器组合收益不足 |
| SFT 与重抓闭环 | 固定输入、模型、噪声逐项对照，先计基线复跑波动。在线观测会变，不能复用示教视觉缓存。重抓评测发现推理打包量改变会引入动作分叉，闭环记录批量与首个分叉动作 |
| 容量与调度 | FastWAM 减微批解决显存，Dojo 减少轮样本会改变学习预算。保留每轮 256 局和组大小，测相同并发下的进程布局。后续按 [EBRL](https://arxiv.org/abs/2609.27547) 分离组内等待和整轮收尾，策略版本、组号与成员对齐 |

## 接现有项目

1. [RoboScope-Kit 物理循环](https://github.com/MINT-SJTU/RoboScope-Kit/blob/3effeff4cd97e01f4f7d05692639adbb3631ca1e/benchmarks/robotwin/roboscope_robotwin_launcher.py#L671-L717)按单小步复用补偿。保留本机 RoboTwin `0008ae68` 的两种原生轨迹定时，实验进程中包装补偿与渲染调用。[回放脚本](../../../exports/visual-steering-1202/ops/sim_trial_twin.py)
2. [RoboScope 原版 Kit 文件](https://github.com/MINT-SJTU/RoboScope-Kit/blob/3effeff4cd97e01f4f7d05692639adbb3631ca1e/benchmarks/robodojo/roboscope.headless.exact.kit)放在测试目录，哈希由代码核对。Dojo `6dddac88` 单独适配[预热补丁](https://github.com/MINT-SJTU/RoboScope-Kit/blob/3effeff4cd97e01f4f7d05692639adbb3631ca1e/benchmarks/robodojo/patches/fast-sim-mode.patch)，显式取帧沿用现有 10 次。沿用 12 月 4 日部署的代码与配置，仿真环境变量从同解释器和仓库的 11 月 27 日快照恢复，保持 GPU 私有绑定。[原生回放](../../../exports/visual-steering-1202/ops/sim_trial_dojo.py) · [固定状态换图](../../../exports/visual-steering-1202/ops/sim_trial_policy.py)
3. [SpatialRT](https://arxiv.org/html/2612.14607v2) 留给视觉后端对照。优先复用 [RoboLab 的批量位姿接口](https://github.com/SHAILAB-IPEC/SpatialRT/blob/3efb6ca85f67396130b714274e786a7a793dde11/spatialrt/adapters/robolab.py#L689-L721) 和[静态背景索引](https://github.com/SHAILAB-IPEC/SpatialRT/blob/3efb6ca85f67396130b714274e786a7a793dde11/spatialrt/ops/splitspace.py#L632-L722)。固定头相机可复用背景几何，腕相机随手移动，要用当前外参重画。先离线同状态换头图，再换两腕，最后在启动时撤下原相机资源，测每卡容量和整轮。低成本改动与后端替换分别归因。

## 判读和交接

- 先对照原版复跑，再看单项。T-E 对齐逐拍状态和三图，T-G 对齐首尾状态、累计物理步、奖励、截断及首次成功小步。D-E/D-G 保留三图、位姿、逐拍奖励、结束标记、有效长度和首帧同状态同噪声换图动作。以整体耗时、首帧、逐项耗时和显存分别报告。只涨局部帧率不算整轮收益。
- 首轮不会自动改正式配置。短测有收益的改动下一轮做固定策略闭环，排序 192 局、放瓶 32 局，列出胜负互换和首次分叉。通过后，GRPO 用同组数、同权重、同更新频率计完整采集、学习与存档。对比每个非零优势组的回报和更新后参数。
- [入口](../../../exports/visual-steering-1202/ops/cabinet_stages.py)只在本批请求存在且三份评测均已齐时调用。两对实验先后运行，同一实验的原版和变化版均绑同一张卡。记录保存在队列目录下 `sim-261214/run-*/comparison.json`，每一路有独立状态和日志，`released.json` 列出未完成项。[CPU 回归测试](../../../exports/visual-steering-1202/ops/test_sim_trial_queue.py)覆盖第三组未满、重复进入和补偿不跨步。
