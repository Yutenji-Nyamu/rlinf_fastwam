# GAR · X186 50k 复现与 187 数据增量

2026-12-30。对照 [π182 资产目录](../../archive185/README.md) 和 [当时的选优记录](../../archive185/winner.md)，按实际训练数据、实际执行代码、模型与逐局结果四项交叉复查。旧模型目录只有模型、标定、原速汇总和说明。已补发运行材料，并单独核对最初部署版本。

## 下载与核对

|用途|公开目录|独立核对|
|---|---|---|
|X186 50k 推理权重与标定|[模型仓 4 件](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fmultitask%2Fxgar186-h160-050000)|[原始回读](../archive187.json)|
|训练、推理、评估、逐局重算|[50k 复现包 15 件](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fxgar186-50k)|[655,740,343 字节全量回读](repro186_checked.json) · [各卷内容](inventory.json)|
|最初部署的两个旧脚本、版本表、复算器|[启动版本 5 件](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fxgar186-50k-start)|[23,802 字节全量回读](init186_checked.json) · [35 份初始版本映射](initial/map.json)|
|187 新增 58 条|[恢复数据 14 件](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=gar%2F187-recovery)|[3,414,729,920 字节全量回读](msplus187_checked.json) · [逐轨验收](msplus187_audit.json)|

每个公开文件都经 ModelScope 目录、匿名下载字节数和 SHA256 三方对照。先前的 4 个模型文件沿用已完成的回执，本轮额外下载 34 件。模型、数据和后续纠正的版本边界如下。

|用途|基池|增量|累计轨迹|有效起点|
|---|---:|---:|---:|---:|
|[π182](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar182-100k/hub182_pool.json)|2,713|0|2,713|599,683|
|[π185](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/185-recovery/delta185.json)|2,713|86|2,799|617,684|
|[X186 50k](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/186-recovery/delta186.json)|2,799|124|2,923|640,086|
|[187 备选池](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/187-recovery/delta187.json)|2,923|58|2,981|651,034|

## X186 50k 的实际训练和评估

- 按上表顺序合并到 186。使用 [X-VLA RoboTwin2](https://huggingface.co/2toINF/X-VLA-RoboTwin2) 原始基座和 train50.zip 中的动作、状态、索引、提示以及标定。完整训练使用 draws50.npy。前三万步计划占 768 万窗，前 10,500 步使用原日程，随后延长到 50,000 步，总量 1,280 万窗。不要拿最早发布的 30k 表当整轮计划。
- [复现包说明](repro186_readme.md)对应发布当时的主包。其后已找回 35 份早期源码中的两份旧脚本。回查最初写入和后续修改，恢复调整并发前的 [安装脚本](initial/evalplus186.py) 和 [评测入口](initial/eval185.py)，实际字节与两项原始哈希完全匹配。另 33 项按脱敏前哈希定位。正式复算采用 xlong186 的 23 份延长日程文件，启动补档单独存放。
- [离线重算](check186.py)编译 182 份源码，核对 1,280 万窗、三档共 9,645 份 follow 输出、两档同景共 480 局和 4,800 个轨迹数组。复算自主原速 177/240，反应式原速 184/240，保持成功 175、182。[运行回执](verified186.json)
- 原始上游依赖、基础权重需按提供的版本单独准备。OmniVGGT 标签、Florence 前缀从图像重建，优化器与候选续训权重保留在受保护服务器目录。未完成的风格与 Astra 终评单独追踪。[队列](../queue186live.md)

```sh
python check186.py ./xgar186-50k ./step-050000.pt
```

## 还原 187 数据

五个压缩卷合计含抽屉 2、交接 17、提篮 23、双罐 0、扫码 16 条，按轨迹分卷。来源为反应式 56 个失败和 2 个静置不稳现场。训练只用接管后的 10,948 个起点。48 条在首次闭爪前接管。此池尚未训练。[数据构建与接管](../recover187/DATA.md)

运行前准备 186 的 2,815 条稠密轨迹清单，108 条 parquet 仍按原方式单独读取。X186 的源文件路径先按本机替换路径占位，输出选新目录。在独立目录已解包并重建，核对 13,928 个三机位时刻、41,784 张图、相机标定、动作与标签。查找表、状态和动作与线上合池散列一致，拟用的 1,280 万窗中 118,190 次命中这批增量。[恢复摘要](msplus187_restore.json)

```sh
python msplus187_restore.py gar/187-recovery
python msplus187_restore.py gar/187-recovery --base joint185/dense158/manifest159.json --xbase x186 --out fresh-187
python msplus187_audit.py fresh-187
```

[187 打包](msplus187.py) · [186 组卷](repro186.py) · [启动版本补档](initial186.py) · [发布及回读](publish187.py) · [还原](msplus187_restore.py) · [复算](msplus187_audit.py)
