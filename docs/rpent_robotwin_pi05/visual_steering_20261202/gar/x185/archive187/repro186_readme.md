# X-GAR 186 · 五任务 50k 复现材料

固定版本，双卡总 batch 256，160 步窗口，一次生成，双臂绝对末端各 10 维。每次更新 256 窗，共 12,800,000 窗。训练池 2,923 条、640,086 个起点。187 新增的 58 条来自本次评估后的纠错，未参与 50k。

## 文件怎么组合

1. 同一数据仓的 evaluation/gar182-100k/hub182_pool.json 给出 2,713 条基池，依次合并 gar/185-recovery/delta185.json 的 86 条和 gar/186-recovery/delta186.json 的 124 条。保留原顺序。用本目录 train50.zip 内的有效索引、末端动作、状态、提示与查找表核对，采用 draws50.npy 覆盖早期 30k 计划。前 7,680,000 个起点沿用 30k 计划。在 10,500 步转入延长日程，见 curve50.json 和 prepared50.json。
2. 原始基座见 [X-VLA-RoboTwin2](https://huggingface.co/2toINF/X-VLA-RoboTwin2)，文件校验见 train50.zip 里的 base-files.json。自训模型、运动学标定、原速成绩从 [既有模型仓](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files/master/experts/multitask/xgar186-h160-050000) 获取。模型 SHA256 为 d5fcac4287d8b7639108054dfb09bb6bf02a4a6a9323f56265034c53f88400c1。
3. 同仓 evaluation/gar182-final/runtime185.zip 提供公用 182 环境和题库依赖。在其项目树上展开 runtime.zip，按目录分别保留 review146 下的 x186、xplus186 和 xlong186。前者覆盖恢复、重拍和语义点。xplus186 包含合池、几何教师派生、前缀、早期训练。xlong186 包含延长日程的训练、引导、推理、follow、原速与反应式执行器。以该目录的 evalext 为准，含 eval142clock.npz。请按当前机器设置 HOME、FAST、COLD 三处尖括号路径占位。sources.json 中 <PARQUET0> 表示 data/chunk-000。还需按原上游安装 RoboTwin2、cuRobo、OmniVGGT 等依赖，视觉前缀及教师缓存按脚本在本地重建。
4. 日志、静态配置、源文件原始散列、题库与训练表见 train50.zip。runtime.zip 的 original-digests.json 保存路径脱敏前源文件校验值，environment.json 记录当前环境版本。初始 sources-run.json 的 eval185.py 和 evalplus186.py 两个早期调度脚本仅留原始散列。实际 50k 使用的 23 个部署文件均按 installation.json 核对。
5. follow.zip 分 30000、48500 和 50000 三档，各有 778 组题、3,215 份生成、报告和原始结果。其余十个包仅对应 50k，按自主原速和反应式原速各五题、每题 48 景。任务序号 0 抽屉、1 交接、2 提篮、3 双罐、4 扫码。每景有 result.json、reaction.jsonl 和 tape.npz，含决策点图像、相机标定、真实状态、物体状态、动作与原始预测。对比时以同景为单位。成功 177/240 和 184/240，其中额外静置 200 个物理小步仍成功 175 和 182。
6. inventory.json 按包记录 SHA256、大小与成绩。可离线复算。仅记录本次已完成的两套原速闭环，风格及 Astra 联评属于独立实验。本发布为复现实验材料，训练优化器、其他权重候选由研究服务器单独保护。
