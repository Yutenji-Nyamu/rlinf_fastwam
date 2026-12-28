# GAR 185 · 五任务恢复轨迹增量

**2026 年 12 月 28 日 23:29:35 发布完毕。** 8 份轨迹压缩卷、抽样表和抽样配置、增量索引、说明共 12 件，5,292,228,625 字节。每件都用匿名请求完整下载并核对字节数和 SHA-256。[发布前清单](delta185-sealed.json) · [匿名回读回执](delta185-verified.json) · [独立还原](delta185_restore.py)。

[182 基础训练池索引](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar182-100k/hub182_pool.json) · [185 增量目录](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=gar%2F185-recovery) · [增量清单](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/185-recovery/delta185.json) · [采集和验收](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/d0cb4e3921ddfebdbf8d33d3ed6e8d627aebfedf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar/recovery185)

182 的 180k 权重在五题各 192 个现场的原速反应式评测中失败 93 次。离线从原轨迹前缀接管，成功并通过静置检验的教师示范共 86 条。其中抽屉 4、交接 35、提篮 27、双罐 0、扫码 20。合计 22,037 步，66,111 张三相机图像。只从每条接管帧起计训练起点，新增 18,001 个。基础池保持原样。

|池|完整轨迹|可训练起点|
|---|---:|---:|
|182|2,713|599,683|
|185 增量|86|18,001|
|合并后|2,799|617,684|

## 恢复方法

1. 按 182 基础索引恢复原池。原始抽屉 parquet 的 108 条另有读入入口，其余 2,605 条构成 dense158/manifest159.json。保留旧注册表中编号 20068–20079 的 12 个占位，不抽取。
2. 取 delta185.json，按 files 中的字节数与 SHA-256 核对 recovery-00.zip 到 recovery-07.zip。八卷可独立解压到同一目录。每个目录是一条完整轨迹。按 items 的原顺序把 folder 相对路径展开到解压目录，追加到旧 dense 清单末尾，另存新的 manifest159.json，原池不改。新 dense 清单共 2,691 条，另有原 108 条。
3. 原 population.json 中 episodes 增加 86，starts 与 expanded 各增加 18,001。按每道题的新增数增加 recovery，并重建事件表、有效长度和索引。对应计算见 [merge185.py](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/d0cb4e3921ddfebdbf8d33d3ed6e8d627aebfedf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar/pi185/merge185.py)。脚本中的存档路径校验面向原服务器，移植后按本清单的相对目录和校验值读取。
4. draws64.npy 是此版本 800 万窗的采样顺序，draws64.json 给出 125,000 次更新和各段划分。仅当原注册表顺序与复用项都保留时才直接使用该数组，索引对应扩展注册表行。数组原始整型字节的 SHA-256 为 b922f68a66bcf441cc50183b16550058e73767cab562b8e9c93e610fa20403a8。抽样中的 follow 为 1,999,610 窗，新增恢复为 154,816 窗。

## 读取每条轨迹

- pass.json 包含任务、种子、指令、事件、接管步 cut、起点和验收信息。文件夹使用相对路径。file_sha256 记录各二进制文件摘要。
- rgb.zst 按动作前画面压缩。offsets.npy 中的第 t、t+1 项标记同帧三图的字节区间。用 Zstandard 解压为 uint8 的 3 × 240 × 320 × 3，依次为头、左腕、右腕。views.npy 是逐帧摘要。
- execution.npz 保存实际发出的 act、关节 q、场景 w、机器人状态 robot、相机内外参和静置结果 after。q.npy 是同一份关节序列的快速读入副本。
- 窗口从 cut ≤ t < n 抽取。输入图像和状态取 t，目标取后续最多 160 步 q，末端缺失部分使用有效长度掩码。接管前保留失败过程，以便重演。由于恢复轨迹来自上述评测现场，比较时单列未进入训练池的初景。
