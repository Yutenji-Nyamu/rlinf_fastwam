# GAR 152 · 风格与重抓增量

配合 [GAR 149 训练集](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=gar%2F149) 的 20,080 个起点使用。把 GAR152-fast.zip、GAR152-careful.zip、GAR152-lift_high.zip 和 GAR152-recovery.zip 解压到同一新目录，运行 `python unpack152.py`。需要 Python 和 NumPy。careful 包含全表、说明和校验程序。

前三卷是同 34 个初景的三种新风格，每条均取 40 个真实观察时刻。恢复卷来自 8 个实际干预现场，5 个重抓、3 个放置，监督起点以通过重放的 manifest.json 为准。相同初景在训练与评测都出现。

每条 NPZ 含三相机 uint8 画面 rgb，顺序为头、左腕、右腕。q 是初始和执行后的 14 维关节指令状态。physical 是每步执行后的物品、抽屉及双手 TCP 位置。meta 是采集记录。第 t 步观测配 q[t] 和 q[t+1:t+51]，监督止于 stop。

训练使用 frames152/manifest.json 中的 text、starts、stop 和 events 或 targets。meta.text 保留采集时的正式评测指令，训练表已改为同初景的专家原文。重抓保留交还控制之后的原始记录，训练只使用交还之前的部分。条件标记为 Style: normal.、Style: fast.、Style: careful. 和 Style: lift_high.。普通任务按 40/20/20/20 混合，独立 5% 不填风格。恢复不加风格。
