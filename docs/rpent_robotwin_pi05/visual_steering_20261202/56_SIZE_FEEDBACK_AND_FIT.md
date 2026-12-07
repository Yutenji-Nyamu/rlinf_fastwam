# 尺寸排序的 96 局评测、训练曲线与数据回收

基座用 384000 起的新 96 个初景重新运行。裸策略和 harness 各做一次。原策略正常完成时，harness 全程不干预；视觉监视触发时，agent 才发细指令和点。正式计分以本轮原生终局为准。每次训练后的评测也采用 96 局。[调度](../../../exports/visual-steering-1202/ops/size_experiment_queue.py) · [轮次与逐局指标](55_SIZE_EVALUATION_QUEUE.md)

这轮裸 π0.5 已跑完，72/96（75%）原生成功。余下 24 局都走满 1,200 步。17 局三块都曾高出初始位置 2.5 cm，其中 12 局最终大小次序错，5 局次序对但间距或前后对齐未达标。还有 6 局只抬起两块、1 局没有块达到该高度。[正式成绩](../../../exports/visual-steering-1202/public/size-fresh96-base-A.json) · [24 个失败的逐局测量](../../../exports/visual-steering-1202/public/size-fresh96-base-A-failures.json)

配对表按 B 组是否确实下发过纠正分别统计各自独胜。另存独胜场景的初始图、指令、噪声身份及首块动作数值差。同场景的两次裸执行也可能因数值差异出现不同终局，零纠正的 B 独胜单列。

## 一次纠正为何可能无效

开发场景 370007 中，agent 两次所指位置距目标中心分别为 0.9、1.3 像素。每次都核对了下一块送入模型的标记图和实际执行的 50 个动作。

| 指令 | 指定手在这 50 步内相对起点的最大位移 | 手离目标最近 | 新闭爪 | 目标抬升 |
|---|---:|---:|---:|---:|
| 右手抓小块 | 0.42 cm | 31.06 cm | 0 | 0 cm |
| 左手抓大块 | 1.28 cm | 13.78 cm | 0 | 0 cm |

两次执行都停在接近阶段。另一场景 370008 出现过 agent 把中块认作大块。正式版同时记录对象身份、直接点击、框选后的 SAM 候选、实际下发像素、指定手闭合与抓起结果，便于将两种错误分开计数。[真实逐动作测量](../../../exports/visual-steering-1202/public/size-grasp-response-1207.json) · [开发实图](../../../exports/visual-steering-1202/public/size-monitor-live-1207.html)

## 单任务训练看两条曲线

第一阶段普通专家做全参数 SFT。官方 50 局共 23,170 帧，B32 训练 2,000 步抽 64,000 个动作窗口，折合约 2.76 倍可用帧数。采样时先抽轨迹再抽帧。Sidney 的 RoboTwin 多任务配置用 B16、50,000 步；OpenPI 的 π0.5 LIBERO 配置用 B256、30,000 步。这里的 2,000 是单任务起始预算。[Sidney 配置](https://huggingface.co/SidneyXie/pi05_robotwin/blob/main/train_config.json) · [OpenPI 配置](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py)

RoboTwin 上的另一份单任务配方是 StereoViT 的 Diffusion Policy，六个任务各自训练，补充表 S6 用 B128、600 个 epoch。一个 epoch 遍历一遍数据，换算成多少次优化还要看窗口总数和 batch。对已有多任务能力的 π0.5，直接用当前模型的动作损失和独立闭环验证拟合程度。[作者补充表 S6](https://kristen-z.github.io/projects/stereovit/static/StereoViT.pdf#page=20)

训练每 100 步汇报平均动作损失。500、1,000、1,500、2,000 步各在同样的 8 个开发种子上试跑；选排对最多的检查点，同分取较早的。最终正式评测另用 96 局。两步双卡短测损失为 0.02395、0.01608，用于打通训练和精确重载。正式训练结束选模时，损失和开发成功率分别绘在同一张 `fit-curve.png` 的两个面板，并保存原数。[曲线读取](../../../exports/visual-steering-1202/ops/size_fit_curve.py) · [双卡两步原值](../../../exports/visual-steering-1202/public/size-raw-smoke-curve.json) · [两步验收图](../../../exports/visual-steering-1202/public/size-raw-smoke-curve.png)

软提示另走冻结基座的路线。机器人少样本原实验冻结 π0.5，为图文端和动作端各学 16 个向量，用 10 条 RoboCasa 示教做动作流匹配。开抽屉在第 750 步达 45%，第 2,000 步为 21.7%。这里试 8、16、32 行；排序提示先学，训练指导提示时保留并冻结排序提示。[原实验 §7、附录 B](https://arxiv.org/html/2609.11310v1#S7) · [实现与 CSPD 对照](50_SIZE_SOFT_PROMPTS.md)

## 每次评满以后收哪些动作

1. 原生成功保留三相机、状态和实际执行动作。原图版用整任务文字；可定位的动作段另制带圆／十字和细指令的视图。若 A、B 在同一初景的动作及物体路径完全相同，只计一份训练样本。两个评测成绩仍分别计数。
2. 原生失败从首次可定位的抓、搬、放错误处交给教师。特权几何和官方动作只用于事后纠正与评分。恢复原生成功后，纠正池只接实际有效的动作区间。服务超时单列待复查，其他场景照常执行。
3. 普通专家的评测回收结束后锁定原图、标记、恢复三池，三次 B32 更新中每池抽 32 个窗口。普通指导模型和三档指导提示共用这份快照；指导评测换用 385000 起的新 96 个初景。以后每轮新增数据单独记来源。

曾用已归档的一轮 96 局验证结果分流，所有 31 个真实失败都取得了教师介入位置。一条 398 动作的成功轨迹完整重放，物体、关节及所存头图的差值均为零。两份训练视图有 398 个相同的状态、动作和双腕图，309 帧取得可监督的标记。模拟连续两个教师个案遇到诊断服务故障，官方动作均获尝试，共触发一次远端诊断；两个个案均保留后续复查记录。[轨迹回归](../../../exports/visual-steering-1202/public/size-feedback-96-acceptance.json) · [重放差值](../../../exports/visual-steering-1202/public/size-success-replay-380078.json) · [自动分流](../../../exports/visual-steering-1202/ops/size_feedback_round.py)

实际训练读取器也已分别取到上述两份视图和一条真实恢复。三种数据均产出三路相机和 H50 动作；抽到的标记窗口距阶段末尾只剩 7 个动作，其余位置按训练约定屏蔽。连续三次 B32 更新的计数为 32／32／32。[真实读取回执](../../../exports/visual-steering-1202/public/size-round-training-views.json)
