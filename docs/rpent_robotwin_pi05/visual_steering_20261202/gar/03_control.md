# GAR · 条件、偏好和外部工具

[主线](README.md) · [轨迹条件](01_constraints.md) · [时间与连续性](02_time.md) · [接线](04_experiment.md)

2026-12-17。下表分开记录已读的实现、只找到论文的机制，以及本项目要做的取舍。

## 最近的直接对照

[RoSE 论文](https://arxiv.org/html/2610.23002v1)按时刻和笛卡尔动作维度给值。常规 IP 编码局部约束表，另列的 IP-RePaint 才在每次去噪后写回。见[方法和代码对照](08_rose.md)。[作者页面](https://robotic-spatiotemporal-editing.github.io/rose.github.io/)有论文和演示。当前 GAR 选可信目标，先看给定相同路点时，补全与直接规划哪种能提高成功率。

## 原始代码和部署选择

|工作|作者资料与可用实现|怎么借|
|---|---|---|
|π0.5|[作者的 PyTorch 代码](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/pi0_pytorch.py)的 action_in_proj 和 embed_suffix。本地 Sidney 推理另走 RLinf。|在动作投影后输入条件，不增加图像和语言 token。|
|π0.7|[报告 §III–VII](https://www.pi.website/download/pi07.pdf)和[作者示例](https://www.pi.website/blog/pi07)使用速度、质量等训练条件，丢弃部分条件后可用 CFG。|第一版随机丢掉整段引导，训练无条件分支。先测单次条件前向，再测两分支外推对延时的代价。|
|π1|[分层执行与优势条件](https://www.pi.website/blog/pi1)把慢速任务推理、动作意图与执行分开。公开 [OpenPI](https://github.com/Physical-Intelligence/openpi) 已核到 π0.5，未核到完整 π1、π0.7 训练配方。|先用阶段函数代替上层。优势标签需要另有价值估计，不能把专家好坏、上游可靠性和引导密度混为一个开关。|
|PrefPI|[论文](https://arxiv.org/abs/2609.40165)从自己生成的轨迹中选偏好，再用偏好条件训练和引导。|留到第二轮。相同接管现场比较两种路径，先用官方成功筛选，再比较碰撞、耗时和轨迹质量。|
|GraspGen 与 GraspGen-X|[GraspGen](https://github.com/NVlabs/GraspGen)和 [GraspGen-X](https://github.com/NVlabs/GraspGenX) 可查 [物体点云](https://github.com/NVlabs/GraspGenX/blob/main/scripts/demo_object_pc.py)及 [场景点云](https://github.com/NVlabs/GraspGenX/blob/main/scripts/demo_scene_pc.py)示例，输出抓取位姿及分数。|先复用 RoboTwin 的可达抓取点和已有逆运动学。再接工具输出，需确认 ALOHA 夹爪、工具中心点变换、碰撞和可达性，分数不直接当作置信概率。|
|Decoding Task Progress|[论文](https://arxiv.org/abs/2608.13474)从 π0.5 的特征读出归一化剩余时间。|先用仿真阶段标签作参照，之后检验特征能否区分抓空、回退和正常推进。单一时间进度不能直接代替接触判据。|
|PhaForce|[论文](https://arxiv.org/abs/2603.08342)按接触阶段调节慢规划和高频力反馈。|原 50 条没有完备的同步六维力矩标签，本轮只借阶段改变引导密度的思路。抓取和放置的接触状态可用仿真检验。|
|DLSS 5|[NVIDIA 开发者控制](https://developer.nvidia.com/blog/whats-new-for-game-developers-dlss-5-with-3d-guided-neural-rendering-nvidia-ace-updates-and-new-rtx-kit-capabilities/)有按语义和手工区域选择，以及结构与明暗的独立强度。公开 [Streamline](https://github.com/NVIDIA/Streamline) 是集成框架。|类比为哪些手、哪些时刻允许修改和允许偏离多少，独立于输入密度。图形接口没有提供机器人训练、FP8 数值等价或一步推理的证据。|

PrefPI、Decoding Task Progress 和 PhaForce 本轮检索了论文、作者页与 GitHub，未核到可直接复用的官方实现。候选以可验证入口为准。主干不依赖这三项。单步生成、低精度、速度和偏好控制按后续独立消融安排。
