# 抽屉 192/192 · 五份软提示复现索引

[实验总索引](../00_INDEX.md) / RoboTwin 2.0 / put_object_cabinet / 2026-12-20

**选用右手重开 27k。** 固定 192 局全部通过。27k、29k、30k 的成功数相同，只有 892 调用了重开提示，分别用 397、399、500 个动作完成。原队列按同分先到保留 30k，本发布按实验负责人选择固定为 27k。用 `cabinet-joint113-reopen113-early-22500-27000` 定位，不跟随最新断点。

|常见需求|入口|
|---|---|
|拿五份提示复跑|[模型、父权重、路由和评测文件](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/joint113-256-adamw-place36000-retry40000-prevent22500-reopen27000) · [绑定与复评](01_reproduce.md) · [运行脚本](run128.py)|
|在另一台机器建立环境|[三个 Python 环境、源码版本与差异](02_environment.md) · [部署代码指纹](code128.json) · [资产与模型枚举顺序](env-assets.json)|
|重建三池和训练|[ModelScope 数据集](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Put-Object-Cabinet-Regrasp-261214/files?path=iterations/261220) · [八份清单](03_data.md) · [训练方法与加速](04_train.md) · [八套实配](train/)|
|看模型接手时的输入和动作|[分镜、逐步数组与读法](05_review.md) · [交互页源码](review.html) · [192 局逐局表](episodes.json) · [提示使用统计](summary.json)|
|核对版本与证据|[24 个发布文件的摘要](model128.json) · [数据回执](data128.json) · [八份权重哈希](training.json) · [独立评测比较](../239_DRAWER_192.md)|

## 运行时只用这五份

|目录|选定步数|如何使用|触发局数|
|---|---:|---|---:|
|task|50,000|槽 1 负责正常抓取、开柜、放置，恢复时仍参与|192|
|regrasp|40,000|槽 2，物品仍可抓时再次接近和夹紧|6|
|recenter|36,000|槽 2，持物后处理放偏和柜沿受阻|10|
|prevent|22,500|槽 2，提前防推落、推远，必要时撤臂再观察|5|
|reopen|27,000|槽 2，右手空拉后重新对准把手|1|

每次模型调用最多激活一份恢复提示，顺序为恢复提示在前、任务提示在后。172 局全程靠任务提示，20 局至少切换一次。1008、1176 都经历重抓和放置纠偏。CPU 物理预演和仿真接触、位姿反馈参与调度。没有在线 agent、GAR 或槽 3 标点。

## 从 188 到 192

1. [188 组合](../217_DRAWER_BEST188.md)剩 70、819、892、964。先改变防推接管时机与撤臂方式，旧权重达到 190。
2. [恢复数据和调度](../229_RECOVERY115.md)增加防推示范，选 22.5k 救回 70，达到 [191](../231_DRAWER_191.md)。
3. [右手重开](../239_DRAWER_192.md)只改变 892，补齐最后一局。正式成绩取环境首次成功。该固定集合用于开发，训练示范与评测有场景重合。

## 本次发布复核

- 模型仓固定修订 `c5095af8e78b2e0b7157c9a17c06244d34264f7d`。24 个文件共 524,080,095 字节，回读 SHA-256 全部相同。CPU 试载五种路由，另保留三份用于续训的父提示。原多任务基座单独下载。
- 数据仓固定修订 `0d9d56202b837cd98286980f325a4587f4a64e63`。新增 50 个文件全部回读，八份清单和 2,304 个抽样窗口相符。八段训练配置实测可重建，按路径重映射和重新起训处理恢复位置。
- [证据打包](../../../../exports/visual-steering-1202/ops/drawer_evidence128.py) · [发布脚本](../../../../exports/visual-steering-1202/ops/publish_cabinet_joint128.py)。本次复核使用原正式评测的 49,832 个动作和 1,108 个执行块，另走通模型绑定和评测入口准备。没有重复训练或重新跑一次 192 局。
