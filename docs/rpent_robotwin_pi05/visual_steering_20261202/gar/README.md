# GAR · Generative Action Renderer for Agentic Robot Manipulation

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
