# GAR 149 · 抽屉恢复训练集

用于 RoboTwin put_object_cabinet 的新一轮对照。取本目录所有 ZIP，合并解压到一个空目录，运行 `python restore149.py` 核对文件与生成本地路径索引。每个 ZIP 可独立解压，原始 108 条示范已包含，无需从其他目录补文件。

- `mix143.json` 标注 50 条正常、39 条旧恢复、19 条新增恢复，共 108 条示范、20,068 个有效窗口起点。仅采样 spans 标注的左闭右开区间，窗口最多 50 步。
- `bank148.json` 和 `bank148/*.npz` 保存 12 份重抓起点。每份只对应一次三相机观测、一个 14 维状态、任务文本和随后 50×14 教师指令。不能拆成 50 个不同的起点。
- `retry_data148.py` 在每 100 次全局取样里随机挑一个位置，专门从原来 4 个和新增 12 个重抓起点中选一个。其他位置按原规则在 20,068 个起点中抽样。引导时刻为张爪 12、撤手 24、重新接近 40。每个样本继续独立抽引导数量，全部有效动作都参与损失。
- `restore149.py` 使用标准库核验全部文件，生成 `mix149-local.json`。训练实现以这个索引和重抓库根目录为输入。采样代码依赖原 GAR 训练环境。
- 原始示范与衍生数据沿用原有许可。[实验代码与两组排程](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/visual-steering-sft-20261202/docs/rpent_robotwin_pi05/visual_steering_20261202/gar/103_queue149.md)
