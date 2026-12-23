# GAR 159 数据发布与读取

本轮沿用[既有 ModelScope 公开数据集](https://modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221)。基础数据在 `gar/149`，本次增量统一放在 `gar/159`。复现使用基础部分和新版增量，旧版风格保留在其原目录。

## 可以直接取得的文件

- [动作包 GAR159-actions.zip](https://modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/159/GAR159-actions.zip) 内有 390 个逐回合 NPZ、索引与说明，共 105,852 个动作。每条轨迹的 commands 是 T×14 个下发动作，q 是 T+1 行关节和夹爪目标。读取第 t 个观察时，预测从 q[t+1] 开始的未来动作。
- [逐轨迹索引](https://modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/159/manifest159.json) 给出初景、所属阶段、控制校验值和本版可训练范围。[还原脚本](https://modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/159/restore159.py) 用于完整分卷。
- 三份文件已分别匿名下载，比对 SHA-256。[下载核验](motion160.json) · [动作打包](release160.py)

## 轨迹与采样

|来源|轨迹|有效起点|10 万步 B32 采样重放|
|---|---:|---:|---:|
|原始专家|50|13,460|512,450|
|恢复|78|8,336|511,393|
|快速|34|7,489|511,820|
|小心|34|10,283|512,626|
|高抬|34|9,166|512,207|
|follow|268|67,345|639,504|
|合计|498|116,079|3,200,000|

其中 390 条增量为新版三种风格 102 条、follow 268 条、恢复 20 条。动作完整保存，训练窗口在读取时裁出。恢复中的失败前缀和交还控制后的动作保留供回放，重复的重抓时刻不重复计数。follow 占 20%，其余各约 16%。约一半 follow 抽共同画面分叉点，另一半覆盖前后时刻。包含区分路线的关键目标时保留它。10 万步抽样重放覆盖全部 6,503 个分叉起点，必需引导遗漏 0。[实际重放计数](draw159.json) · [训练读取器](style_data159.py)

## 完整图像分卷

逐步三视图单独归档，共 53 卷。每条轨迹的头相机、左右腕相机、控制指令、关节目标、物理位置和完成回执在同一卷。先核对成功、再静置 200 小步、核对数组形状和哈希。follow 还要对照各分支共有前缀的全部画面。

采集优先形成包含 7 条完整轨迹的 fast-03，后续按初景复用原生相机。先上传已核验的独立卷。完整发布须见所有分卷和 `volumes.json`，文件列表以卷表为准，动作子包可独立使用。

[采集调度](sweep160.py) · [首卷次序](order160.py) · [就绪分卷上传](stream160.py) · [整轨归档校验](pack159.py) · [还原方法](guide159.md) · [双卡实测](145_batch160.md)
