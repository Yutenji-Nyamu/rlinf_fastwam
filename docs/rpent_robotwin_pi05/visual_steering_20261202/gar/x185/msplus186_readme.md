# RoboTwin GAR · X186 五任务增量

本目录只包含本轮新增的 124 条轨迹、实发动作标签及训练索引。旧数据保留在原目录。所有场景均来自原生 X-VLA 五题各 48 局里的失败初景，每景选一条能在 RoboTwin 通过判分并静置 200 个物理小步保持成功的轨迹。96 条由教师纠正，28 条通过更换执行器完成。该数据用于补训练，不能将教师回放通过数当作模型成功率。

|按顺序还原|新增轨迹|新增有效起点|累计轨迹|累计有效起点|
|---|---:|---:|---:|---:|
|[182 全量索引](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar182-100k/hub182_pool.json)|2,713|599,683|2,713|599,683|
|[185 恢复增量](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/185-recovery/delta185.json)|86|18,001|2,799|617,684|
|[本目录 X186](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/186-recovery/delta186.json)|124|22,402|2,923|640,086|

## 如何使用

1. 按 182、185 索引顺序还原。原始抽屉 108 条走 Parquet，另有 2,691 条在 185 版 dense158/manifest159.json。保留原编号、占位和扩展行。
2. 本目录 11 个独立 ZIP 按 delta186.json 的 files 逐个校验字节数与 SHA-256，再逐卷解压至同一 frames 目录。每个键是一条轨迹。file_sha256 给出各文件摘要，pass.json 与索引对应条目一致。按 items 顺序将 folder 相对路径展开，依次追加到旧 2,691 条后，新版 dense 共 2,815 条。旧 108 条单独读取。抽屉 53 只使用 xrecover186-0-53-smooth，保留原先 30 步，随后接入平滑纠正。
3. 三机位共 29,783 个动作前时刻，89,349 张图。offsets.npy 的第 t、t+1 个数标出 rgb.zst 中同帧三图的字节区间。Zstandard 解压为 uint8 的 3 × 240 × 320 × 3，依次为头、左腕、右腕。views.npy 存逐帧摘要。execution.npz 含内参 intrinsic、逐步外参 extrinsic、场景 w、静置结果 after 和机器人实测状态 robot。q.npy 与其中 q 相同。
4. 只抽取 cut ≤ t < n 的起点。每一步的观测用当前图像和登记的 q[t]，本轮动作监督用当步实发的 act[t]，窗口至多 160 步，末端不足部分按有效长度屏蔽。q[n] 仅为终态。旧 2,799 条沿用各自历史标签。16 条 ee_then_qpos 前缀的 act[:cut] 只占位，重放前缀用 ee 和 plans.npz 的左右臂规划子步，再执行 suffix。其余 108 条用完整关节命令重放。
5. 新增的 X-VLA 双手末端状态、目标和查找表分别在 state20.npy、issued20.npy、lookup-extra.npy。每臂位置 3 维、旋转 6 维和闭合量 1 维。三表均为 22,402 行，分别追加到旧状态表、动作表、查找表。查找表四列依次为整池轨迹编号、帧号、提示编号、物理起点编号，均从零计。沿用旧提示表，依次追加尚未出现的 text。admitted.json 按轨给出首个扩展索引 start、首个物理编号 physical、协作区间 coop 和命中次数 draws。新增扩展行自 824493 起，新增物理编号自 617684 起。
6. draws256.npy 是本轮全池实际抽样顺序，共 7,680,000 个扩展行号。draws256.json 记录批量 256、30,000 次更新与抽样分布。新增轨迹被抽到 184,053 次。holdout.json 按任务记录原独立初景、已进入训练的初景和剩余独立初景。固定 240 局可作为同景对照，其中独立初景从 162 减至 73。

|任务|新增轨迹|新增起点|抽中窗口|独立初景|
|---|---:|---:|---:|---:|
|放入抽屉|13|2,740|39,165|22|
|交接积木|25|6,005|30,586|14|
|装罐提篮|27|5,350|36,966|15|
|双罐入盒|30|5,944|48,783|11|
|扫码|29|2,363|28,553|11|

[可复用的采集、动作编码与合池程序](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202/docs/rpent_robotwin_pi05/visual_steering_20261202/gar/x185) 包括 recoverwide、poolplus186、msplus186_restore。推理权重、训练存档和可从图像重建的模型缓存不在本目录。
