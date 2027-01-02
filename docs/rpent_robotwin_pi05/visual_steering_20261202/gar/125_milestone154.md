# 154 · 抽屉 fast 里程碑与复现入口

**[补档与原路径恢复](pi187/review198.md)**　152 的 30k、45k 独立补档，本页 44k 保留。另补齐后续测速中缺失的一份快照。

[导航](README.md) · [全 192 局比较与回放](126_cases154.md) · [下一版数据](127_follow154.md) · [吞吐、队列及续训](128_perf154.md)

## 用哪一份

选定 **gar152-one 的 44,000 步，Style: fast. 前缀，CFG 1，反应式控制**。同一权重还能使用 normal、careful、lift_high 或省略风格。192 个固定初景里，fast 1 成功 188 局，normal 186 局。成绩表与逐局数据见[实测](126_cases154.md)。

|复现要素|固定版本|
|---|---|
|动作专家、引导层与元数据|[ModelScope 模型目录](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar152-style-44000) · [5 件文件的校验值](model-verified154.json)。推理权重 2,773,889,747 字节，配合原冻结基座使用|
|训练、数据构造、推理、环境|[GitHub 固定源码包](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/download/gar-style-fast-44k-20261223/GAR152-style44k-source.zip) · [包指纹](source154.json)。535 项及校验清单，冻结自 `8e8ff340c77c92e53c2436e0da5638ea6935e117` 与实际部署快照|
|基础训练池|[149，含早期数据及重抓增量](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=gar%2F149) · [基础来源及取数](105_data149.md)|
|本版数据增量|[152，风格及恢复](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=gar%2F152) · [两版 13 件文件及哈希](style-files154.json)。两个目录合用，已核对原匿名回执、远端大小和压缩包散列|
|训练轨迹|[50k loss 记录](loss153.json) · [曲线及旧快照](121_results153.md) · [训练实配](119_queue152.md)|
|逐组大件|[ModelScope 评测归档](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar152-style)。[44k fast 1 全 192 局](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar152-style/44000-6-fast-1.0.zip) 已[匿名核验](archived154.json)，共 3,347 项、42,441 步、983 次调用。[同权重原速 192 局](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar152-style/44000-5-normal-1.0.zip) 也已通过回读。每个条件通过整组核验后独立打包，文件名包括步数、通道、风格和 CFG。19 组完成后生成 groups.json|
|扩充数据|[154 follow](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=gar%2F154) 单独版本，供下一版比较|

每局保存输入相机、初始状态、模型提案、实际下发动作、物品和末端位置、触发与验收、任务结果、终帧、回看视频。视频按模型观察和重规划的时刻取帧，逐步轨迹在 executed142.npz。复查碰撞以逐步轨迹为准。权重与数据按版本路径和校验值定位，不依赖服务器当前目录名或持续变化的工作分支。

## 训练沿革

从 Sidney π0.5 RoboTwin 多任务基座 `e49e2ab` 开始，走过以下三段。各段独立计步。

1. `gar117-raw` 单任务动作专家。用 50 条正常专家示教学习抽屉任务，取 50k。
2. [gar143-one](90_run143.md) 从上面的 50k 初始化。加入稀疏动作目标与恢复示范，训练一步生成，选 48k。原十步引导模型和独立蒸馏试验均没有进入这条权重链。
3. [gar152-one](119_queue152.md) 从上面的 48k 重新计步，加入风格文字、条件隐藏和扩展恢复数据。完整训练 50k。500 步平均 loss 在 44k、45k、50k 分别为 0.00031973、0.00039564、0.00031656。末次同时最低，因此按去重规则另评 44k 和 45k。里程碑选 44k。继续训练使用最后的 50k 全状态，见[续训安排](128_perf154.md)。

## 数据怎样逐版增长

|快照|增量|不同训练起点|
|---|---|---:|
|原专家|50 条|13,460|
|恢复池|重抓、纠偏、防推、重开共 39 条|18,823|
|143|19 个新失败现场的教师恢复|20,068|
|149|12 个重抓起始窗口|20,080|
|152|102 条风格示范各取 40 个起点，8 条追加恢复共 624 个起点|24,784|
|154|另增 93 对分叉窗口，分成 186 个样本|24,970|

训练固定数据版本。新版本按清单叠加。已经发车的任务继续原清单，另外的 A/B 对照保留 149。80k 保持 152，因此可直接比较延长训练的效果。

## 风格如何注入

按[动作阶段](116_style152.md)调整正确示范。快速主要缩短空中接近和横移。小心主要延长下探、对齐和放置下降。高抬重新求解搬运路径。每种新风格、每个初景选一个通过物理执行的版本。34 个初景合计 102 条，任务与额外静置均通过。正常示范同批重放 34/34，静置 32/34。记录见[教师构造](design152.json)。

正常分支上 normal、fast、careful、lift_high 的抽样比例为 40%、20%、20%、20%。新风格用固定文字前缀，独立隐藏 5% 使同一模型学会不带前缀的生成。恢复流单独抽样。训练仍是 14 维动作，50 步，监督全部有效关节与夹爪位置。每次反应式先自主提案，物理预演发现危险后重新取图并按需给目标，验收通过后执行。代码见[采样](style_data152.py)、[CFG](cfg152.py)、[分段恢复](split152.py)、[测量](metrics152.py)。

推理时 U 仅含任务，C 增加风格，画面、引导点与噪声相同。结果为 U + w(C − U)。w=1 只算 C，大于 1 才需要两份，在一个批内合并。放大的是对应时刻的动作向量差。教师数据没有给每个数值强度单列标签。
