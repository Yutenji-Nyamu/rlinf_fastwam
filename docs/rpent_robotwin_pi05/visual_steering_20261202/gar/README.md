# GAR · Generative Action Renderer for Agentic Robot Manipulation

[CAR 研究设计](../car/README.md) · [RoboTwin 50 题清单和五题同景结果](../car/evaluation.md) · [HL 开发方法](../car/learning.md)

**186 · 当前入口**　[六项复查与证据](x185/action186.md) · [0.75 正式训练](x185/scale186.md) · [删点与采样](x185/semguide186.md) · [每题 48 景](x185/panelcheck186.md) · [五题 124 个失败及接管](x185/xremedy186.md) · [Astra 抽屉 24 轮](astra186/rpent-return.md)

**186 · 五题 240 景已完成**　[原生 X 结果和完整 24 路实测](x185/turn186.md) · [与 π 同景查错](x185/failuremap186.md) · [接管尝试](x185/xresume186.md) · [稀疏教师逐景索引](x185/semextra186_index.md) · [双卡训练、预取和梯度](x185/traincheck186.md) · [恢复原 RPent](astra186/rpent-return.md) · [复盘](x185/incident186.md)

**186 · 12 月 29 日晚**　[前三题成绩、24 路压力与加速对照](x185/eeprobe186.md) · [稀疏目标和训练抽样](x185/selection186.md) · [Astra 直接控制](astra186.md) · [当前优先级](plan186.md) · [187 再做三个 RUA](agents187.md)

**186 · 12 月 29 日**　[原始 X 抽屉 48 景与失败明细](x185/drawer186.md) · [新队列、B256 × 30k 和双卡验证方法](x185/live186.md) · [新引导接口](x185/xdata186.md) · [187 的 Ora 主动给点与三个对照](agentplan186.md)

- [186 第三轮五题讨论](plan186.md) · [X-VLA 基座对照](x185/base186.md) · [三个 Agent 和夹爪接口](rua186.md) · [185 在线耗时及提速](pi185/io185.md)

- [182 终评新结果与 185 优先级](decision185.md) · [Fast-RUA 与 PEAR 审阅动作](interaction185.md) · [OraSim 关节版](orasim185.md) · [时距和监督](network185.md)

- [GAR 185 · 下一轮](plan185.md)　[五题 778 组和握把分叉](follow185.md) · [三头结构](heads185.md) · [预测时距](when185.md) · [PEAR / Fast-RUA](rua185.md) · [Ora](ora185.md) · [X-VLA](xvla185.md)。186 留给后续选项。
- [GAR 184 · 复盘](review184.md)　[下一轮方法和保留候选](methodnext182.md)。

- [GAR 183](baselines183.md) · X-VLA、Ora、PEAR 与 Fast-RUA 的同题抽屉验证。

- [GAR 182](plan182.md) · 五任务、队尾基线、[三栏教师视频](cases182.md)、[语义点与邻域梯度](method182.md)、[后续研究](later182.md)。

- [GAR 181](next181.md) · [50 题 × 192 局基线](protocol181.md) · [完整轨迹](pool181.md) · [改变开柜顺序](order181.md) · [视觉规则](vision181.md) · [160 步引导](guide181.md) · [任务选择](aux181_tasks.md) · [辅助监督](aux181_supervision.md) · [渲染强度](aux181_strength.md)

[90k 发布核验、持物回放和实际推理批宽](203_checks180.md) · [新恢复与原训练池的区别](repair180.md)。

**GAR 180，12 月 26 日**　[百步 90k 里程碑](200_milestone180.md) · [下载与逐局索引](hub180_assets.md) · [关掉预演的代价](201_control180.md) · [恢复示范](repair180.md) · [握把、200 步和动态批宽](202_next180.md)。

**GAR 179，12 月 26 日**　[百步训练、12 组闭环、远端引导与推理批宽](198_results179.md) · [视觉函数及 20 局松爪回放](199_geometry179.md)。174、175 均完成。90k 四档 749/768，快速 189/192。新规则仅做离线实验。

**GAR 178，离线实验**　[视觉判断、70 号对照和控制器回放](197_vision178.md) · [百步语义选点与下轮优先项](196_next178.md) · [逐批数据](visual178.json)。当前 GAR 174 不变。

**GAR 177，离线复查**　[分段训练、续训资源与缓存](193_sampling177.md) · [语义引导与百步窗口](194_semantic177.md) · [视觉纯函数与 1,289 次反应索引](195_geometry177.md)。本轮保留 GAR 174 训练和正式评测。

**GAR 176**　[恢复与缓存](190_runtime176.md) · [8 号样本和分开调节](191_guidance176.md) · [视觉分流与控制器验证](192_preview176.md) · [下版确认项](189_next175.md)

**175 · 2026-12-25**　[资产总表与九组影片](186_assets175.md) · [选点、权重与双条件 CFG](187_methods175.md) · [12 组评测、函数和缓存](188_queue175.md) · [下一轮增加 9 条恢复与 20 点](189_next175.md)

**174 · 2026-12-25**　[百步训练与简化评测](183_horizon174.md) · [100k 和 93k 双里程碑](182_results174.md) · [九组三栏连续视频和指标](184_follow174.md) · [恢复预演与函数验证](185_recovery174.md)

**173 · 2026-12-25**　[三份权重与资产](177_results173.md) · [引导 CFG 与重点监督](178_guidance173.md) · [九条恢复示范](179_failures173.md) · [百步主线](180_window173.md) · [评测集维护](181_benchmark173.md) · [三栏视频与原始数据](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/gar170-follow-100k-20261225)

[172 · 170 训练结果和闭环](172_status172.md) · [交互复算页](review172.html) · [100 步数据与引导](173_window172.md) · [ECT 和跟随](174_follow172.md) · [FP8](175_precision172.md) · [训练与执行适配](176_engineering172.md)

[171 · 下一步做什么和当前队列](167_roadmap171.md) · [交互式复算图](review171.html) · [引导与训练](168_training171.md) · [速度、窗口与交互](169_execution171.md) · [对照、展示和文献](170_studies171.md) · [多任务与额外监督](171_supervision171.md)

[170 · 十万步正式重训和两套评测](165_train170.md) · [99 组评测与五份权重](166_assets170.md) · [可筛选网页](assets170.html)

[170 · 三栏录像只保留模型控制的搬运与放置](164_model170.md)

[169 · 抓取到松手的连续三栏录像和分段虚线](162_full169.md) · [重开 10 万步的学习率和分叉抽样](163_schedule169.md)

[168 · 44k 三档搬运，连续三机录像、原数据与重画代码](160_carry168.md) · [分段采样、学习率与 320 万次抽样对照](161_sampler168.md)

[167 · 同一起点的三档搬运与物理回放](158_carry167.md) · [训练内存、缓存切换和快盘核查](159_memory167.md)

[166 · 498 条整池还原、93 组服从评测与内存恢复](157_pool166.md) · [数据下载说明](pool166.md) · [还原脚本](restore166.py)

[164 · 逐步补采查重与速度](155_capture164.md) · [评测录像保存了什么、全程录像成本](156_video164.md) · [评测优化和入口](152_eval163.md) · [双卡实测](evidence164.json)

[163 · 79k 里程碑、源码与 41 卷评测](151_milestone163.md) · [评测加速和代码索引](152_eval163.md) · [10 万步优先交接](153_queue163.md) · [公开下载和视频质量](154_release163.md)

[162 · 80k 与 A 组 41 组新成绩](149_results162.md) · [60 组逐局数据](matrix162.json) · [采集与 10 万步排期修复](150_queue162.md)

[161 · 公开资产与下载入口](147_assets161.md) · [视频密度与动作配套](148_quality161.md) · [54 组数据索引](assets161.json)

[160 · 78,500 存档交接及真实双卡选档](145_batch160.md) · [ModelScope 数据与分卷](146_release160.md) · [进度查询](status160.py)

[159 · 10 万步与配套评测优先队列](143_queue159.md) · [整轨迹归档、六类采样](141_episodes159.md) · [双卡预检与选档](142_speed159.md) · [93 组旧模型跟随度](144_follow159.md)

[158 · 逐步拍摄和完整轨迹](138_dense158.md) · [follow 与抽样](139_follow158.md) · [双卡预检与缓存](140_speed158.md) · [370 条索引](ledger158.json)

[157 · 实测与恢复](135_eval157.md) · [训练起点和十万步抽样](136_data157.md) · [follow 区间和数据预览](137_range157.md)

[156 · 评测并发、预演加速与正式入口](133_eval156.md) · [数据版本、风格标签及 follow 抽样](134_data156.md)

[155 · 19 组全量与下一版数据验收](132_check155.md)

[155 · 24 路交接和预演计时](130_eval155.md) · [44k、50k 和 careful 加测](129_scores155.md) · [三种示范、follow 与下一版](131_next155.md)

[154 · fast 里程碑、代码与权重](125_milestone154.md) · [11×192 闭环和 140 次实测](126_cases154.md) · [follow 93 对与版本清单](127_follow154.md) · [并发整改及 80k 队列](128_perf154.md)

[153 训练曲线与 44k 配对实测](121_results153.md) · [反应式控制和 CFG](122_control153.md) · [同场景多种轨迹](123_pairs153.md) · [训练、采样和 4 行推理](124_perf153.md)

[152 风格实测](116_style152.md) · [标签、配比与 CFG](117_cfg152.md) · [重抓与放置](118_recovery152.md) · [50k 和 19 组评测](119_queue152.md) · [训练速度与长期计划](120_perf152.md)

[151 新反应式 187 分、192 局录像和 8 局接管](111_results151.md) · [点数、腕角与重抓实测](112_sampling151.md) · [三种风格与 CFG](113_styles151.md) · [100 / 200 步](114_horizon151.md) · [缓存修复和继续提速](115_perf151.md)

[150 新反应式 187/192 与评测计划](106_panel150.md) · [SFT 和评测耗时](107_speed150.md) · [原专家听得懂引导吗](108_steer150.md) · [局部速度、平滑与 CFG](109_conditions150.md) · [论文与实验设计](110_reading150.md)

[149 新反应式评测与两组训练](103_queue149.md) · [看懂末端虚线](104_render149.md) · [视频、动作和末端轨迹完整包](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/download/gar-48k-20261222/GAR-25-render.zip) · [新数据与复现](105_data149.md)

[148 主相机逐动作对照与标记](100_video148.md) · [重新观察、重抓判断与采样](101_policy148.md) · [公开数据和历史录像](102_archive148.md)

[147 两栏视频与 48k 诊断](97_review147.md) · [19 次救回](rescues147.md) · [六局失败逐项对照](98_pairs147.md) · [发布包与复现索引](99_archive147.md)

[146 里程碑 · 48k 反应式 186/192](93_milestone146.md) · [给点得失与对照](94_cases146.md) · [训推复现与加速](95_runtime146.md) · [逐局索引](96_episodes146.md)

[145 一步 GAR 正式评测与 48k 案例](92_results145.md) · [19 组成绩与动作对照](results145.json) · [复算脚本](audit145.py)

[143 重训与速度](90_run143.md) · [108 条完整数据](dataset143.md) · [反应式与评测入口](91_reactive143.md) · [上一版 2,880 局归档](archive143.md) · [本轮核验记录](proof143.json)

[142 一步 GAR](87_one.md) · [训练与双卡实测](train142.md) · [19 组评测](88_matrix.md) · [逐局视频](record142.md) · [新增 19 个恢复现场](route142.md) · [性能和归档](89_runtime.md)

[141 进度总览](81_overview.md) · [纯端点蒸馏](endpoint141.md) · [引导如何监督](82_x0.md) · [恢复判断](84_recovery.md) · [抓姿](pose141.md) · [训练数据](mix141.md) · [显示复用](83_render.md)

[一步与十步同权重实测](80_results.md) · [恢复整批 39 条](pool140c.md) · [按进场难度压缩重抓](pool140d.md) · [303 个标记和逐条索引](pool140d_labels.json)

[140 总览](77_iteration.md) · [阶段回退](route140.md) · [首抓腕向](pose140.md) · [恢复删点](pool140.md) · [两个手机现场](pool140b.md) · [一步蒸馏和条件训练](78_one_step.md) · [渲染和计时](79_speed.md)

[当前决策 · 从推理到训练](73_decisions.md) · [状态进度与物理接管](74_signals.md) · [四类恢复池](pools139.md) · [14 维训练](75_joint.md) · [400 步](cap139.md) · [时间排序与新场景加速](76_perf.md)

[700 步与反应式给点](71_reaction.md) · [6 局实际接管](carry138.md) · [12 局自主腕角](wrist138.md) · [末端条件与完整监督](72_condition.md) · [8 路和 4 路建场](scene138.md)

[引导为何掉分 · 训练抽样、已知格、轨迹、进度与 Kimodo](66_diagnosis.md) · [建场变慢追踪](timing137.md)

[三份权重五档引导的正式成绩和耗时](64_matrix.md) · [模型如何响应目标、抓取折返和放置案例](65_cases.md)

[每组 32 分钟花在哪、显存查询实测与建场并发对照](63_startup.md)

[引导训练首批命中缓存的启动修复与验收](62_resume.md)

[自主三组正式成绩、逐波计时与引导评测预算](61_eval_time.md)

[单盘快照、冷恢复与训练对 Ray 的依赖](60_snapshot.md)

[双卡跨进程缓存的正式训练记录、命中率与配对耗时](59_shared_live.md)

[17.5k 交接与双卡共享缓存实测](57_shared.md) · [GAR 评测的物理执行与完整耗时](58_eval.md)

[缓存能否跨训练复用](55_reuse.md) · [13.5k 存档时的 GPU 负载对照](56_device.md)

[自主训练 · 计算变慢的分段核对与实测缓存收益](54_speed.md)

[自主长训 · 从 10k 轻量断点接回、修复双卡损失汇总](53_resume.md)

[双卡引导段实测 · 缓存命中、两卡错开缺帧、主存并行拼批和连续两次存档](../238_SPEED126.md)

**[当前训练入口和断点格式](52_runtime.md)** · [主存、显存和 B64 实测](../237_SPEED125.md) · [双卡结果](../speed125.json)

[八项训练优化和待跑项目](../235_SPEED124.md) · [AE 分开存档](../236_GAR_AE124.md) · [上轮双卡速度](../234_SPEED123.md)

**[当前训练 · 普通抽屉动作专家 → 192 局选点 → 引导补全](47_train.md)**

**[同一目标放在第几步](window118.html)**　[样例与 160 万次抽样](49_cases.md) · [三份权重 × 五档现场引导](50_eval.md) · [新排程和滚动存档](51_storage.md)

**[交互示例　为什么省掉第 231 步的引导，以及每个窗口实际给几处目标](walk116.html)**

[项目总索引](../00_INDEX.md) / GAR　·　[第一阶段定版](38_bound.md)　·　[首版设计决策](44_design.md)　·　[训练分布](45_sampling.md)　·　[π0.5 接线](46_bridge.md)

**只告诉模型一两个操作目标，它能把剩下的双臂动作补好吗？** 先在 RoboTwin 抽屉做单任务对照。开发时由 agent 写函数，测试时冻结函数。上游负责选目标，动作专家负责补动作，执行时用实际反馈重新决策。

|阶段|当前结论|接下来回答什么|
|---|---|---|
|一　固定函数|8 个手臂目标、3 次开合，187 局直接完成，5 局追加目标，合计 192/192。后段仍有特权反馈|保留这条几何执行参照，视觉替代单独验证|
|二　标注和训练|首版只标 50 条官方示教。每条 7 个姿态加 6 个夹爪标记，下一段 50 步里可用 0–4 个。实权重两段反向已通过|[第一段 50k，按成功数选点，再接 50k](47_train.md)。[每份各跑 0–4 点，合计 2,880 局](50_eval.md)，按同一权重比较|
|三　增量|保留 50 步主干，长窗口、衔接、一步生成等在主干之后单列|先看阶段触发的 100 步能否减少重规划，再看首动作延迟|

## 怎么读

1. **先看一次握把**　[四组真实示教](example115.html) · [怎么看输入与答案](41_samples.md) · [一个受阻的真实现场](preview1176_photo.html)及[说明](21_preview_1176.md)。交互页可下载后离线打开。
2. **再看两个决策**　[8、7 和 4 各是什么，五次补救是否进了训练](44_design.md) · [为什么先学自主，再以少量点为主](45_sampling.md)。
3. **看实现**　[提取标记](label114.py) → [抽样](curriculum116.py) → [归一化后写入目标](conditioning115.py) → [进入动作专家](bridge116.py) → [模型和损失检查](46_bridge.md) → [现场规划](planner119.py) → [十五组评测](../../../../exports/visual-steering-1202/ops/gar_matrix119.py)。

## 实验树

- 第一阶段　固定函数
  - 输入与执行　[函数职责](14_fixed_task.md) · [首轮完整任务](19_stage_one.md) · [抓取和松手](22_pick_place.md) · [双臂顺序](23_execution.md) · [搬运和释放](26_carry.md) · [抓点与受阻](29_baseline.md)
  - 简化路线　[密到疏](17_dense.md) · [给几个点](32_density.md) · [夹爪时机](34_semantic.md) · [臂爪分别加点](36_mixed.md) · [抓物开柜](37_prefix.md) · [两点放置与逐局统计](38_bound.md)
  - 视觉替代　[把手](15_vision.md) · [左手定位](20_object.md) · [初始抓姿](24_visual_grasp.md) · [特权替代清单](25_transfer.md) · [空拉和卡爪](27_visual_feedback.md) · [八局重抓实图](28_retry.md) · [遮挡与腕向](31_retry.md) · [重抓后继续放置](33_retry112.md)
- 第二阶段　官方示教与动作专家
  - 数据来源　[第一版训练规划](18_sft.md) · [函数轨迹的改道问题，后续再用](30_training.md) · [旧逐通道抽样](35_sampling.md) · [当前语义标注](39_labels.md) · [现场何时能给目标](42_alignment.md) · [换序与碰撞](43_order.md)
  - 接口与实验　[更新哪些参数](07_action_expert.md) · [XYZ 与整臂的区别](40_ik.md) · [样本与损失](41_samples.md) · [原始标签和临时接口取舍](44_design.md) · [强度分配](45_sampling.md) · [模型验证](46_bridge.md)
- 第三阶段　增量和参考工作
  - [长窗口和蒸馏](16_horizon.md) · [RTC、渐进生成、速度](02_time.md) · [阶段、偏好、风格与外部工具](03_control.md)
  - [Kimodo、4Director、稀疏生成](01_constraints.md) · [RoSE 的输入](08_rose.md) · [agent 相关工作](13_agent_refs.md)
- 设计演变　[早期索引](EARLY.md) · [原始方案](04_experiment.md) · [50 条数据](05_data.md) · [夹爪时机](06_timing.md) · [已撤下的软提示方案](09_prior_design_1217.md) · [agent 分工](10_agent.md) · [旧路线图](11_roadmap.md) · [工具首测](12_tools.md) · [早期删点](example113.html) · [定版对照](example114.html)

## 结果怎样区分

- 192/192 是固定函数配插值的首次成功。额外推进 200 个物理小步只看稳定性。34/34 是能匹配初景的示教重建。两项均与训练后的模型成绩分开记录。
- [恢复软提示 191/192](../231_DRAWER_191.md)和[四套性能模板与 SpatialRT](../230_SIM_PAUSE.md)都有单独入口。GAR 首版不加载软提示，正式评测沿用原生物理和相机。
- 早期页面保留当时的假设。现在采用的是阶段一至三、无在线 agent、按整窗总数给点。上游和示教时刻分开处理。
