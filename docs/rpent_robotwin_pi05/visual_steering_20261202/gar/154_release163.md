# 79k 公开下载与评测数据质量

[里程碑](151_milestone163.md) · [加速实测](152_eval163.md) · [41 卷索引](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar163-dec24/groups.json)

## 已核验的下载入口

|用途|下载和验证方式|
|---|---|
|[固定源码包](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/gar-style-fast-79k-20261224)|匿名下载，894 个文件逐个对 SHA-256，全部一致。[GitHub 回执](git-verified163.json)|
|[79k 推理模型](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar154-style-79000)|匿名读回 4 份说明与配置，完整计算 2,773,889,747 字节权重的 SHA-256，与服务端文件清单及源文件一致。[模型校验](model-verified163.json)|
|[评测目录](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar163-dec24)|公开 README.md、groups.json 与本地一致。前四卷已核验，可成对下载。索引中的每个文件名对应计划发布的一卷。已核验清单见[阶段回执](partial163.json)，后续卷继续后台上传。[目录校验](index-ready163.json)|

### 优先下载的两组对照

- 79k 同一权重改变文字条件，下载 [fast 1](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar163-dec24/extension-79000-fast-1.zip) 和 [normal](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar163-dec24/extension-79000-normal-1.zip)。
- A 组 50k 同一权重改变引导方式，下载 [自主](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar163-dec24/A-50000-k0.zip) 和 [反应式](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar163-dec24/A-50000-reactive.zip)。

评测视频可以看策略每次接到的画面。要逐步复现抓取、释放，使用同目录的 executed142.npz。录像帧数包含在同一相机画面上更新动作轨迹的帧，真实取图时刻另计。

|范围|视频及轨迹对|视频编码帧|真实取图时刻|控制步数|
|---|---:|---:|---:|---:|
|79k 全档|2,112|87,323|15,733|621,220|
|其中 fast 1|192|6,168|1,165|41,381|
|A 组全档|3,648|149,096|27,387|1,057,036|
|全部 41 档，含 72k、80k 和 44k 加测|7,872|341,179|61,719|2,445,413|

以 79k fast 1 为例，真实画面中位数每局 6 次。全部 7,872 段均为观察点录像。训练集 gar/159 另做全程逐步三相机采集，不能与这些评测录像混算。

## 如何核对一局

- 用 `group.json` 查权重与档位，用 `formal/A/seed-*/review142.json` 对照初景和真实取图时间。`frame_steps` 每行给出画面来自哪一步、叠加的动作轨迹更新到哪一步。
- `executed142.npz` 内的 `issued14` 是实际下发的 14 维动作，`qpos_target14` 是关节目标，`guide14` 和 `known14` 配套使用。左右末端、物品、抽屉、把手和夹爪分别有记录。
- [逐卷检查脚本](quality163.py) 接收含 groups.json 和已下载 ZIP 的目录。它核对 MP4 帧表、相机时间戳、连续控制步号与数组长度。[逐卷结果](quality163.json)另存，视频完整性检查不改任务分数。
