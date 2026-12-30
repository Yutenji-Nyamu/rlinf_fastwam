# GAR 187 五题恢复增量

沿用 [182 训练集](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar182-100k/hub182_pool.json)、[185 增量](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/185-recovery/delta185.json) 和 [186 增量](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/186-recovery/delta186.json)。在 2,923 条的基础上增加 58 条，完整训练池含 2,981 条、651,034 个可用起点。X186 50k 训练时只使用前三批。

五个压缩卷包括 13,928 组三机位、标定、机器人和物体状态、实际控制、接管步和阶段事件。抽屉、交接、提篮、双罐和扫码分别新增 2、17、23、0、16 条。来源是 X186 50k 反应式评测的 56 个失败和 2 个静置不稳。全部采用关节命令回放和纠正并验收，原生末端控制的成功率另列。48 条在首次闭爪之前接管，10 条在之后。

只训练 cut 到 n−1，对应 10,948 个新增起点。state20 是 q[t] 的末端编码，issued20 是实发 act[t] 的末端编码。lookup-extra 为轨迹、时刻、提示词和物理编号。新增扩展行从 846,895 开始，新增物理编号从 640,086 开始。原数据 108 条 Parquet 已计入，另外 2,873 条在合并清单。

delta187.json 按顺序列出文件、每轨摘要与父版本。draws256.npy 为拟用的 12,800,000 窗计划，前 7,680,000 窗是初始 30k 顺序，admitted.json 的 draws 为该段次数。其余 20k 按 draws256.json 的种子重排，整份计划涉及 118,190 个新增窗。计划不代表已训练。额外图文与 OmniVGGT 特征从相机图像重建。

[增量还原及检查工具](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202/docs/rpent_robotwin_pi05/visual_steering_20261202/gar/x185/archive187) · [采集、接管与合并](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/b66170a4c4108154b126e7431746f3c04b35e1b5/docs/rpent_robotwin_pi05/visual_steering_20261202/gar/x185/recover187)
