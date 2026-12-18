# GAR · 谁写函数，谁循环执行，谁看动作草稿

2026-12-18 · 早期参考 · [主线](README.md) · [抽屉工具原型](drawer_tools.py) · [末端位姿和关节桥接](action_bridge.py) · [夹爪时机](06_timing.md)

**一个值得先做的例子。** 右手抓住把手后，函数定出沿滑轨拉开的末端目标。左手已经夹着物品，先只给保持闭合。抽屉打开，左手再给退出柜沿、跨过去、对准三个姿态。GAR 补足双手动作。若预览显示前臂撞柜，增补一个避让点重画。若已在中央且适合释放，只指定左爪打开。模型和函数能处理的情况自行继续。需要新策略时才请 agent 看图。

## 四份直接参考

|工作|真正可以借什么|在抽屉上如何用|
|---|---|---|
|[The Harness: One Agent Harness for Anything that Acts](https://web.eecs.umich.edu/~stellayu/publication/2026harnessCoRLL.html)，CoRL 2026 LBR|[方法和表 1](https://web.eecs.umich.edu/~stellayu/publication/doc/2026harnessCoRLL.pdf#page=2)由模型先写 Python，反应函数每 40 ms 运行。启动、程序结束、未能处理的事件再调用上层模型。RoboDojo 2,100 局，Simate-beta 的成功率从 27.96% 到 33.54%，每局平均 3.3 次模型调用。表中 33.95 到 39.59 是综合分。|agent 给出一份可重复运行的计划，常规换阶段和已知失败都由函数处理。按次记录 agent 调用、工具运行、GAR 前向，三项分别计时。这里核过论文，未确认对应控制器的可复现实验源码。|
|[InteractVLA: Turning VLAs into Interactive Tools for Agentic Robotic Manipulation](https://arxiv.org/html/2611.22584v1)，2026|冻结策略，通过测试时梯度让动作接近末端目标，允许沿时间寻找合适的到达步。还向上层反馈轨迹、相机投影和已执行前缀，供修改目标或动作。[运行接口](https://github.com/LingwuPro/InteractVLA/blob/main/code/interactvla/runtime.py#L198-L230) · [投影、手爪和局部编辑](https://github.com/LingwuPro/InteractVLA/blob/main/code/interactvla/feedback.py#L130-L199)|预览只展示候选，接受后才下发。输出同时带原关节值、末端位置、方向轴与爪宽。图上叉号表示指定点，曲线表示生成计划。上游只说“越过柜沿”时，由函数暂定时间，单独记录时间来源。|
|[ReKep: Spatio-Temporal Reasoning of Relational Keypoint Constraints for Robotic Manipulation](https://proceedings.mlr.press/v270/huang25g.html)，PMLR 2025|[主循环](https://github.com/huangwl18/ReKep/blob/main/main.py#L88-L167)把各阶段目标与沿途需要保持的约束分开，重新感知后检查是否要回退。每轮解下一子目标和连接路径，执行部分动作后再读状态。|分开判断“已到中央”和“途中仍夹稳”。如果抽屉关闭，先修右臂，再决定左臂后续目标。几何求解直接执行可作同等目标下的对照。|
|[3D HAMSTER: Bridging Planning and Control in Hierarchical Vision Language Action Models through 3D Trajectory Guidance](https://arxiv.org/html/2606.31329v1)，2026|把上游输出表示成图上位置、目标深度和夹爪动作。可给悬空的轨迹点指定深度。[作者发布的上层推理接口](https://github.com/DAVIAN-Robotics/3D_HAMSTER/blob/main/README.md#L23-L28) · [预测示例](https://github.com/DAVIAN-Robotics/3D_HAMSTER/blob/main/README.md#L54-L72)只含规划器。|点到把手表面可读测量深度。点到柜沿上方空气时，沿视线读到的往往是背后柜板。要从三维柜沿和留空高度算出目标深度，再补腕姿。|

## 如何从现有函数走到真正的 agent

1. **先跑固定函数。** 复用[阶段判断](../../../../exports/visual-steering-1202/inference/cabinet_slots.py)、[首抓失误](../../../../exports/visual-steering-1202/inference/cabinet_regrasp_slots.py)、[风险判断](../../../../exports/visual-steering-1202/inference/cabinet_judge75.py)和[当前调度](../../../../exports/visual-steering-1202/inference/cabinet_route75.py)。这些函数识别阶段或风险。恢复动作仍要借助现有教师、现场目标生成工具或模型。把依赖仿真真值的变量单列，才能与视觉版比较。
2. **让函数发末端引导。** 左右各可给 0 至 5 个时刻。姿态和开合分别指定，允许一臂只有夹爪值。控制统一按同一时间轴的 14 维关节和开合执行。预览时通过正运动学回到末端。旧的观测已被执行改变，先更新位置再修改后续目标。
3. **最后引入 agent。** 先运行一次无引导草稿，或按计划直接给几个目标。预览时画双臂、朝向、爪宽、物体与柜沿，标出即将执行的前缀。只在函数缺目标、未解决异常或需要核准时回调。实际碰撞还需看臂杆、相机外壳和所持物，末端线经过不能说明整臂畅通。

## 最值得验证的区别

已有工作分别覆盖了写程序、低频调用、反馈预览和姿态修改。GAR 的关键问题是给同一组目标、同样多的 agent 调用，学习补全能否用更少的指定动作完成操作。

- 同现场先比几何路径直接执行、原模型不加引导、训练后的 GAR 空/单点/多点。若再对照 InteractVLA 式测试时引导，保持末端目标、相机、初景和执行长度相同，另计推理时间。
- 例一用 563 和 1008 对比“仅给中央”和“再加外撤”。例二用 1519 对比“提前写死张爪”和“到位后再指定”。记录实测位姿、碰撞、松开时偏差和最终成败。用完整 192 局检查原有成功的保留情况。
- 对比每块都问 agent、只在阶段变化调用、只有函数处理不了才调用。分别报告常规局、异常局的调用次数、首动作时间与完成时间。轨迹更长时，是否可以维持较少调用需要实测。
