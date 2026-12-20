# Agent＋VLA · 项目索引

[双卡引导段实测 · 缓存命中、两卡错开缺帧、主存并行拼批和连续两次存档](238_SPEED126.md)

**当前入口 · 2026-12-20**

- **[抽屉 192/192 复现索引 · 选定 27k](drawer192/README.md)** · [五提示复评](drawer192/01_reproduce.md) · [环境](drawer192/02_environment.md) · [三池](drawer192/03_data.md) · [训练](drawer192/04_train.md) · [视频与动作](drawer192/05_review.md)
- [GAR 夜间与恢复后速度差异 · 缓存命中、双卡执行和功耗](gar/54_speed.md)
- [抽屉恢复达到 192/192 · 五份提示、892 逐步对照与选点](239_DRAWER_192.md) · [开柜轨迹与训练曲线](reopen127.html)
- [GAR 从 10k 轻量断点恢复 · 双卡损失汇总和存档轮换](gar/53_resume.md)

- [GAR 实际双卡 · B32 与 B64、冻结图文缓存、断点恢复验证及正式采用项](237_SPEED125.md) · [运行与存档](gar/52_runtime.md)

- [训练速度 · 八项进度、主存缓存和显存](235_SPEED124.md) · [动作专家存档](236_GAR_AE124.md) · [重开损失](233_REOPEN120.md)

- [右手重开与 GAR 训练速度复核 · 双卡逐步计时、存档去重与下次交接](234_SPEED123.md)

- [右手重开历史进展和排期](233_REOPEN120.md) · [19k 快照](reopen122.html) · [11.5k 快照与排期估算](reopen120.html)。

- [GAR 三级实验树](gar/README.md)　[首版取舍与五个补救场景](gar/44_design.md) · [Kimodo 和五种抽样对照](gar/45_sampling.md) · [多任务 π0.5 实权重验证](gar/46_bridge.md)。[抽屉 50k → 三次 192 局选点 → GAR 50k](gar/47_train.md)。两段均只使用 50 条官方示教。
- [恢复软提示 191 的 ModelScope 归档及推理组合](231_DRAWER_191.md)　[新调度和三份防推权重逐局比较](229_RECOVERY115.md) · [右手重开训练](226_TRAIN113.md)。三组重开评测已完成，接续 GAR，最后恢复旧阶段标点。
- [同一个点在第几步](gar/49_cases.md) · [魔方交互](gar/window118.html) · [三份 GAR 权重各跑 0–4 点，共 15 组](gar/50_eval.md) · [训练调度和精简滚动存档](gar/51_storage.md)。
- [四模板与 SpatialRT 暂停交接](230_SIM_PAUSE.md)　保留已有配置、实验和代码入口。性能开发暂停。
- [实验文档核对与维护](232_EXPERIMENT_DOCS.md)　项目方案、实验、结论用 Git，设备现场和账户信息本地管理。

## 以前的进展

- 12 月 19 日 · [GAR 真实训练样本](gar/41_samples.md) · [四段交互实图](gar/example115.html) · [位置与腕向](gar/40_ik.md) · [训练与现场顺序](gar/42_alignment.md) · [换序物理对照](gar/43_order.md) · [恢复防推 191/192](229_RECOVERY115.md) · [训练曲线](recovery-115.html) · [抽屉建场](227_TWIN115.md) · [放瓶渲染与重置](228_DOJO115.md)

- 12 月 18 日 23 时更新 · [GAR 3＋3＋2 通过 192 局](gar/38_bound.md) · [实图与删点](gar/example114.html) · [七个专家姿态与 50 步上限](gar/39_labels.md) · [两套恢复数据逐帧通过](225_CAPTURE113.md) · [训练及基线进度](226_TRAIN113.md)

- 12 月 18 日 23 时 · [GAR 三组实图选点](gar/example113.html) · [语义选点与执行](gar/34_semantic.md) · [主干训练只标专家示教](gar/35_sampling.md) · [两套三池采集](225_CAPTURE113.md) · [两份提示训练和七次对照](226_TRAIN113.md) · [四模板当前状态](146_SIMULATION_TEMPLATES.md)

- 12 月 18 日 21 时 · [GAR 四个实图窗口与两种删点对照](gar/32_density.md) · [7 个重抓现场和 1 个持物接力](gar/33_retry112.md) · [三种软提示任务的区别、恢复触发与更新后的池子](223_PROMPT112.md) · [四个性能模板的选择和原生相机测试入口](224_SIM112.md)

- 12 月 18 日 19 时 · [GAR 第一阶段定版](gar/29_baseline.md) · [第二阶段数据试跑](gar/30_training.md) · [视觉重抓与八组原图](gar/31_retry.md) · [软提示四个失败与两套三池](221_PROMPT_POOLS.md) · [四模板启用情况](220_SIM_GRIPPER.md) · [两套 SpatialRT 模型对照](222_RT_POLICY.md)

- 12 月 18 日 18 时 · [抽屉 188/192 云端权重与配方](217_DRAWER_BEST188.md) · [最高组四个失败现场](219_BEST_PREFIX.md) · [GAR 固定函数 192/192](gar/26_carry.md) · [空拉和卡爪](gar/27_visual_feedback.md) · [重抓 8 组实图](gar/28_retry.md) · [独立通用控制对照](218_SIM_CONTROL.md) · [模板的适用范围](146_SIMULATION_TEMPLATES.md)

- 12 月 18 日晚 · [全 36k 推理组合与复现](214_DRAWER_JOINT_36K.md) · [补测最佳 188 和四种现场](215_DRAWER_CASES.md) · [GAR 双臂执行与落稳](gar/23_execution.md) · [左手视觉抓姿](gar/24_visual_grasp.md) · [去特权计划](gar/25_transfer.md) · [早期研究与交互页](gar/EARLY.md) · [四模板与完整回放](216_SIM_DECISIONS.md)

- 12 月 18 日 17 时 · [联合三组与混搭回执](211_MIXED_QUEUE.md) · [逐局得失与三个恢复池](213_JOINT_CASES.md) · [GAR 第一阶段](gar/19_stage_one.md) · [左手视觉定位](gar/20_object.md) · [1176 交互示意](gar/21_preview_1176.md) · [四模板实测](212_SIM_PROGRESS.md)

- 12 月 18 日傍晚 · [GAR 单任务函数、视觉与训练设计](gar/README.md) · [九组单项与联合队列](209_DRAWER_QUEUE.md) · [15 组评测耗时及优化取舍](210_SIM_OUTCOMES.md)

- 12 月 18 日下午 · [放置 36k 完整复现和 ModelScope](206_PLACEMENT_36K.md) · [三盘归档](207_STORAGE_1218.md) · [抽屉和放瓶性能实验](208_SIM_1218.md)

- 12 月 18 日 · [抽屉 40k 前六组和放置 36k 的 185/192](205_DRAWER_40K_UPDATE.md) · [保形曲线与开合时机](gar/06_timing.md) · [四模板与渲染取舍](146_SIMULATION_TEMPLATES.md)

- 12 月 17 日晚 · [抽屉原生画面复用，192 局在线对账和两个快速选项](202_CAMERA104.md) · [放瓶静态细节对照](203_DOJO104.md) · [抽屉机械臂网格与动作](204_TWIN104.md) · [四套性能模板](146_SIMULATION_TEMPLATES.md)
- [抽屉示教的窗口及开合时间统计](gar/05_data.md)

- 12 月 17 日晚 · [抽屉 192 局原生图重建、真实策略对照和换波清理取舍](201_NATIVE_SUFFIX.md) · [四路模板采用情况](146_SIMULATION_TEMPLATES.md)

- 12 月 17 日晚 · [抽屉换波实测与驱动锁](200_PAIRED.md) · [抽屉建场拆解](197_TWIN_AUDIT.md) · [放瓶控制和判分](198_DOJO_NATIVE.md) · [六局按动作查原生图](199_RT_PREFIX.md)

- 12 月 17 日晚 · [四套默认配置和采用结论](146_SIMULATION_TEMPLATES.md) · [抽屉 96 路在线双波、独评换波显存](194_TWIN_NATIVE.md) · [放瓶判分与终止检查](195_DOJO_SCORE.md) · [低分辨率相机、传图和 SpatialRT](196_RT_HEAD.md)

- 12 月 17 日 · [抽屉四组权重与按需快速评测](190_DRAWER_QUICK.md) · [四套默认配置](146_SIMULATION_TEMPLATES.md) · [抽屉两波与第三波](193_TWIN_WAVES.md) · [放瓶判分](191_DOJO_SCORE.md) · [双仿真 SpatialRT 对照](192_RT_COMPARE.md) · [大文件索引](122_STORAGE_LOCATIONS.md)

- 12 月 17 日 · [放置 25k 选定权重和推理复现](187_PLACEMENT_25K.md) · [三路续训至 40k、组合调度与双卡重跑](189_DRAWER_40K.md) · [放瓶 GRPO 八轮耗时分析](188_SIM_PRIORITY.md)

- [12 月 17 日 · 抽屉六组新权重、54 局物理复验与放瓶 180 次策略对照](186_SIM_PROGRESS.md) · [逐组和逐帧数据](sim-92.json)

- [SpatialRT · 只换回原生桌面的动作对照](185_DOJO_TABLE.md) · [逐次记录](sim-84.json) · 未进默认模板。

- **[四个仿真性能模板，默认启用与未采用项](146_SIMULATION_TEMPLATES.md)** · [固定输入和运行入口](184_SIM_DEFAULTS.md) · [配置核对结果](sim-83.json)

- [放瓶 · 控制器每小步只用一次已算好的关节指令](183_DOJO_MOTOR.md) · [13 组并发复测](sim-82.json)

- [放瓶 · 180 次策略决策与换手案例](182_DOJO_POLICY.md)　对比相机、输入尺寸、物体与背景。直接采用空桌和贴图的组合被淘汰。

- [放瓶整轮瓶颈、几何判分和共享内存传图](181_DOJO_RUNTIME.md) · [逐项证据](sim-80.json)

- [抽屉哪些场景需要重跑、CPU 并发和放瓶输入对照](180_DRAWER_CPU.md) · [逐项计时](sim-79.json)

- [抽屉放置调度、192 局判分复验与 SpatialRT 取舍](179_RT_DECISIONS.md) · [轻量记录](sim-78.json)

- [13 份权重、回中 44.5k 归档与四局动作对照](177_DRAWER_STABILITY.md) · [四模板耗时、动态阴影与相机位姿](178_SIM_SHADOW_AND_POSE.md)

- [三池 261216、固定批量 15 组与权重位置](175_DRAWER_POOLS.md) · [抽屉 CPU 预演、跨种子速度与放瓶成像](176_SIM_CPU_AND_WARM.md)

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

- [两波分别计时与重置分解](150_TWO_WAVES.md) · [抽屉和放瓶相机对照](151_SPATIALRT_TWIN.md) · [抽屉八局与重拉判断](152_DRAWER_EIGHT.md)

- [四路仿真按历史并发回放](148_FULL_WIDTH.md) · [三相机误差定位、材料与去残影对照](149_SPATIALRT_PARITY.md)

- [抽屉重抓 50k · 46,500 步 184/192，接手前缀与六档对照](143_CABINET_REGRASP_50K.md) · [公开推理组合](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/regrasp-256-adamw-step46500)
- [四个仿真性能模板、采用的优化、复现命令](146_SIMULATION_TEMPLATES.md) · [首帧建场与相机校准](147_RESET_AND_RGBD.md)
- [抽屉、放瓶入桶 · 仿真加速实测](144_SIMULATOR_REPLAY_RESULTS.md) · [SpatialRT 三相机与策略动作](145_SPATIALRT_DOJO.md)

- [RoboTwin 与 RoboDojo · 独评、GRPO 的历史实测、首轮回放和采用条件](142_SIMULATION_SPEED.md)

- [抽屉与尺寸排序归档 · 15 项训练、37 组正式评测、逐局结果、权重与数据入口](141_EXPERIMENT_ARCHIVE.md)

- [抽屉七组成绩 · 877 魔方和 929 鼠标的单槽与重抓实图对照](140_DRAWER_REGRASP_CASES.md)

- [抽屉 50k＋重抓 27k · 权重和三池备份、配对评测、1242 的时机差异与续训](139_DRAWER_REGRASP_50K.md)

- [抽屉重抓 · 双卡对照、正式续训与监控修复](138_REGRASP_B32.md)

- [抽屉重抓训练 · 三池预热、整步速度与反向开销](137_CABINET_REGRASP_TIMING.md)

- [抽屉首抓 · 关键段切法、8 个教师恢复现场、三池混合与按需切换](136_CABINET_REGRASP.md)

- [抽屉槽 1 · 50k 权重备份、19 条失败、触发时间与重抓方案](135_CABINET_SLOT1_REGRASP.md)

- [抽屉 384 局逐动作核对 · 两组失败分类、199 单手对照、开度修正](134_CABINET_FAILURES.md)

- [抽屉三档测速与历史加速项对照](133_CABINET_PREVIEW_SPEED.md) · [排序切换时机](131_SORT_CHUNK_BOUNDARY.md) · [抓取和成功恢复三池方案](132_SORT_GRASP_PROPOSAL.md)

- [抽屉接触与阶段回退](128_CABINET_CONTACT.md) · [抽屉双卡逐项提速](129_CABINET_SPEED.md) · [24 局积木抓取](130_SORT_CONTACTS.md)

- [抽屉主线 · 队首、三层训练与十组评测](126_CABINET_PIPELINE.md) · [三段切换与速度验收](127_CABINET_CHECKS.md)
- [尺寸排序 · 66 局不同结果、两路权重与公开备份](125_SORTING_ROUTE_REVIEW.md)

- [槽 2 三组 192 局逐场对照、间距问题和槽 3 训练](123_SLOT3_AND_PAIRED_EVAL.md) · [三槽提速和采用条件](124_SLOT3_SPEED.md)

- [服务器大文件位置与迁移记录](122_STORAGE_LOCATIONS.md)
- [三段正式权重与 192 局组合](113_SLOT2_PRIVILEGED_SORTING.md) · [大块 30k 的训练加速与实测](121_SLOT2_END_TO_END.md)

- [大块训练的主存、快盘视觉库与注意力求导实测](120_SLOT2_RAM_EXPERIMENT.md)

- [五项整步对照、前向门控及逐模块时间](119_SLOT2_FORWARD_AND_BACKWARD_TESTS.md)

- [四万步槽 2 的正式 GPU 时间线与后续优化顺序](118_SLOT2_FUSED_HOTSPOTS.md)

- [双槽训练的 GPU 实测与优化取舍](116_SLOT2_WHOLE_STEP_TRIALS.md) · [三个子任务的槽 2 初始化](117_SLOT2_INITIALIZATION.md)

- [策略噪声与评测成绩口径](106_EVAL_NOISE_AND_REPORTING.md) · [训练加速索引](107_TRAINING_SPEED_INDEX.md) · [推理和仿真评测加速索引](108_EVALUATION_SPEED_INDEX.md)

- [训练与快速评测的加速条件](94_ACCELERATION_SCOPE_AND_MEASUREMENTS.md) · [尺寸排序 261209 标记与恢复快照](95_EXISTING_POOL_SNAPSHOT_261209.md)

- [快盘存档与快速评测的配对实测](93_FAST_WORKING_AND_EVAL.md) · [加速总览、算子与跨作业缓存](92_SORTING_ACCELERATION.md) · [八组裸模型评测及用时](91_SORTING_QUEUE_FORECAST.md)

- [软提示初始化](89_PROMPT_INITIALIZATION.md) · [冻结视觉特征实测](90_FROZEN_VISUAL_CACHE.md) · [排序队列时间表](91_SORTING_QUEUE_FORECAST.md)

- [正式 96 局的固定种子、指令和逐局检查](86_FIXED_EVALUATION_96.md) · [π0.5 双端提示与 CSPD 的数据流](87_PROMPT_NETWORK_DATAFLOW.md) · [最新训练耗时、主要算子和提速方案](88_SORTING_OPTIMIZATION_EVIDENCE.md)

深圳 1 机 5、6 卡分三批运行尺寸排序。先评原基座、动作专家及 32／16／8 行，再训评 256 行，最后训评两组 64 行。八种模型共用一张 96 局场景与指令表。完成后接瓶子 GRPO，数据处理另排。[现行队列与场景协议](84_SORTING_PHASES_AND_COHORT.md) · [显存、通信与存档](85_SORTING_MEMORY_AND_STORAGE.md) · [逐步 loss 曲线](http://127.0.0.1:9045/size-loss-scales.html)

- [尺寸排序实验索引](47_SIZE_RANKING_INDEX.md) · [官方 clean 与指令、图像来源](80_SIZE_CLEAN_AND_PROMPT_DECISIONS.md) · [多任务权重及推理源码备份](71_SIDNEY_INFERENCE_BACKUP.md)
- [公开专家与恢复数据](43_RECOVERY_PACKAGE_AND_RESUME.md) · [特权恢复案例](61_SIZE_RECOVERY_CASEBOOK.md) · [分段与四槽提示](68_SIZE_SUBTASK_SWITCH.md) · [官方 50 条分段实图](http://127.0.0.1:9045/size-subtask-gallery.html)
- [后台存档对照](79_SIZE_HOST_CHECKPOINT.md) · [命令失败与工作方式复盘](81_COMMAND_FAILURE_REVIEW.md) · [过去的预算与评测](77_SORTING_30K_AND_LANGUAGE.md)

## 历史断点与专题

**12 月 7 日已暂停造数和服务器 Codex。** 初始 3,200 场全部结束。1,912 条自然成功，真实失败救回 100 条，185 次设施跳过。该次封存的数据从下列入口查看。

深圳 1 机 5、6 卡在 12:43 启动了单独的瓶子任务 GRPO，从原 Dojo 权重重训，采用终点奖励。[配置与运行回执](33_EXPERT_RELEASE_AND_QUEUE.md)

- [断点、各类数量、三块盘的存储位置](41_FREEZE_AND_DATA_INVENTORY.md)
- [官方动作从哪一阶段接手，近期恢复为什么失败](42_STAGE_AWARE_RECOVERY.md)
- [100 条完整恢复数据如何下载、读一帧、续接工作](43_RECOVERY_PACKAGE_AND_RESUME.md)

[公开恢复数据集](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Recoveries) · [公开专家数据集](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Steering) · [本地轨迹与关键帧](http://127.0.0.1:9045/)

## 断点以前的实验和交付

失败恢复先用官方任务动作与仿真真值，规则接不了再由服务器 Codex 写程序。一次跨任务复查找到了共用的返回值错误，追回一条被漏计的双耳锅成功轨迹，并开始复跑受影响的旧程序。[恢复的三层分工、成功率和具体失败](40_RECOVERY_LAYERS_20261207.md) · [挂杯、罐子、盖章的官方程序及回执](39_RECOVERY_ITERATION_MUG.md)

为什么真实失败难救回，以及修了哪些流程，见[恢复结果与复测](38_RECOVERY_FAILURE_EVIDENCE.md)。[单独看按尺寸排积木的 4 × 4 图](http://127.0.0.1:9045/blocks-ranking-size-100062-4x4.png)

50 个任务的完整专家数据已公开，共 2,500 条、549,787 帧、22.17 GiB，含全部三相机原图。[ModelScope 完整专家数据](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Steering) · [发布与下载验证](36_DATA_RELEASE_AND_CLOUD.md)

本地轨迹页有 30 条新采样例，共 12,973 帧。16 条自然成功、14 条成功恢复均已走通训练读取。双耳锅可看到单手托住到两手抬起的完整过程，盖章可看到抓取、移动、放下到松爪。[双耳锅](http://127.0.0.1:9045/?source=recovered&task=lift_pot#seed-100015) · [盖章](http://127.0.0.1:9045/?source=recovered&task=stamp_seal#seed-100049) · [反复扫码](http://127.0.0.1:9045/?source=natural&task=scan_object#seed-100004) · [标注与复核](37_COLLECTED_CONTACT_REVIEW.md)

数据从哪来、agent 思考时是否录帧、恢复怎样用代码和计费，见[35 采集与恢复实测](35_DATA_AND_AGENT_AUDIT.md)。GitHub 已有哪些、ModelScope 整包有多大、何时纳入新数据，见[36 发布清单](36_DATA_RELEASE_AND_CLOUD.md)。

**一份视觉＋细语言数据，一次 π0.5 SFT，覆盖 RoboTwin50。** 2,500 条官方专家轨迹全部通过当前复核，549,787 帧可用。新增数据标注、交互复核及联合版发布完成后做正式 SFT。[下载专家数据](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/robotwin50-expert-visual-v0.1.1) · [数据和队列](33_EXPERT_RELEASE_AND_QUEUE.md)

[本地轨迹网页](http://127.0.0.1:9045/?task=adjust_bottle) · [两条真实失败恢复](http://127.0.0.1:9045/recovery/) · [采集状态与GRPO曲线](http://127.0.0.1:9045/status.html)。每任务3条不同质轨迹，多帧并排；全部图片在E盘，无需登录。

**当前先修数据语义：点表示 agent 要求的高层目标，抓取执行后清旧圆点，放置完成后清旧十字。** 锤子指方块、倒桶指大桶开口、面包指锅内中心；不把普通抬手轨迹画成任务目标。

专家另外换样 54 条覆盖 50 任务。新采已换样复查 16 条自然成功与 9 条成功恢复。扫码盒面的目标点、重抓锤柄的起始帧和闹钟接触点均已修订。[换样与实际修订](37_COLLECTED_CONTACT_REVIEW.md) · [专家抽查](32_RANDOM_REVIEW_AND_CONTACT_FIXES.md)

| 想了解什么 | 入口 |
|---|---|
| 本轮所有要求、已交付和还在跑的事 | [21 交付核对](21_DELIVERY_20261205.md) |
| 点标哪里、谁决定语义、谁计算坐标 | [22 标注与复核](22_POINT_SEMANTICS_AND_REVIEW.md) |
| agent、监视、成功/失败采集、恢复、一次训练 | [23 完整工作链](23_DATA_AGENT_COLLECTION_AND_TRAINING.md) |
| 额度、模型档位、真实工作过程 | [24 用量与选择](24_CODEX_QUOTA_AND_MODEL_CHOICES.md) |
| 别人已经发布哪些RoboTwin/RoboDojo标签 | [25 可用数据](25_RELEASED_ANNOTATED_DATA.md) |
| 每个任务的圆点和十字各指什么 | [26 全50任务语义表](26_TASK_POINT_CONTRACTS.md) |
| 这次为什么标错、怎样一起修、哪些还没验证 | [29 高层目标修订](29_TASK_GOAL_REVISION_1205.md) |
| 真实推理怎样清旧点、监视函数怎样召回agent | [30 在线指挥](30_INFERENCE_POINT_CONTRACT.md) |
| 原数据怎样变成标签、看图反馈、再生成与训练数据 | [31 完整复核循环](31_PIPELINE_REVIEW_LOOP.md) |
| 随机换样本、麦克风/扫码/叠块、颜色和初标旧规则 | [32 本轮检查与修订](32_RANDOM_REVIEW_AND_CONTACT_FIXES.md) |
| 为什么现在16环境、仿真API能提供哪些点 | [28 显存与几何实证](28_PARALLEL_MEMORY_AND_GEOMETRY.md) |
| 训练参数和多任务配方依据 | [09 训练与多任务](09_TRAINING_AND_MULTITASK.md) |
| GRPO退步线索与下一项终点奖励 | [19 GRPO诊断](19_GRPO_TERMINAL_REWARD_REVIEW.md) |

内部接续用[27](27_INTERNAL_HANDOFF_20261205.md)，不作为用户必读材料。三组实图审查：[01–17](audit_1205/TASKS_01_17.md)、[18–34](audit_1205/TASKS_18_34.md)、[35–50](audit_1205/TASKS_35_50.md)。原研究想法见[01](01_USER_IDEAS.md)，来源矩阵见[08](08_RECIPE_SOURCE_MATRIX.md)，[11](11_INPUT_OUTPUT_EXAMPLES.md)保留历史输入输出，当前接口以22／26／30为准。研究边界集中在RESEARCH_CAVEATS。
