# 恢复数据：照 Agentic-Teacher 接现有沙箱

更新：2026-12-02。先读 [06 来源比较](06_RECOVERY_SOURCES.md)；逐项原文见 [08 配方证据表](08_RECIPE_SOURCE_MATRIX.md)。

## 1. agent 在沙箱里具体做什么

Agentic-Teacher 让 VLA 先执行，失败后由 agent 找介入点、写可执行恢复程序、根据实际结果修改程序，再收集成功轨迹训练 VLA。这直接对应“agent 进去写代码采恢复数据”。[论文 §3、附录A–D](https://arxiv.org/html/2611.17394v1)

本工程已有 RoboTwin 和 RPent，所以沙箱首先是**已有仿真的任务副本＋观测/动作接口＋执行反馈**。agent 写的是调用已有接口的恢复程序；程序真正驱动仿真机器人，执行器记录动作和结果。

## 2. 原文步骤与本地对应

| 原文实际步骤 | 本工程对应 | 原文位置 |
|---|---|---|
| 每任务 50 次基座 rollout，收集失败 | 选定 A2B 任务，让当前 π0.5 执行并保存动作前缀；50 是论文原预算 | Appendix D |
| 选阶段入口或 failure window | 看失败轨迹，返回介入帧与恢复子任务 | §3.2、Appendix A/B |
| 重放原动作前缀到介入状态，再核对应观察 | 复用 seed reset 与 QPOS 出口 | §3.2–3.3 |
| 先试一个失败例，再两个，再扩到其余，根据反馈改程序 | 同一 agent 看图、调用工具、改代码、再执行 | Appendix B |
| 原 VLA 前缀与成功恢复段组成成功轨迹 | 保留两段动作来源与连接位置 | §3.3、Appendix C |
| 同批成功 rollout 与修复轨迹合并，用 flow-matching 训练 | 继续 π0.5 SFT，保留 Sidney QPOS14 合同 | §3.4、Appendix D |

本工程新增组合是：给这些成功动作的阶段配上 GR00T 2 式抓放提示。**恢复动作生成采用 Agentic-Teacher，视觉标签采用 G.2。**

## 3. 复用哪些动作接口

RPent 已有 `move_to / rotate_wrist / set_gripper / release`；`move_to` 调原生 planner 生成 qpos waypoints，再逐步执行。RoboTwin 的 `grasp_actor / place_actor / move_by_displacement` 根据当前物体或末端位姿生成动作，可供教师程序复用。

源码：[RPent primitives](https://github.com/RLinf/RPent/blob/161be6bfe7574c4b9770abd5b53617136127bb98/robots/robotwin/primitives.py#L288)、[RLinf 环境出口](https://github.com/RLinf/RPent/blob/161be6bfe7574c4b9770abd5b53617136127bb98/robots/robotwin/rlinf_env.py#L367)、[RoboTwin 专家函数](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/envs/_base_task.py)。

第一步工程接入可从当前偏离状态就地采一段恢复；重复试程序时按原文用 seed＋动作前缀重放。恢复程序按介入阶段调用底层动作片段。

## 4. 训练样本保存什么

原文保存实际机器人数据并转成 LeRobot。本工程沿相同动作监督原则，采用既有 Sidney 字段：当前三相机、14维状态、实际执行 QPOS14、对应子指令，以及新增的抓放点与手臂。记录源回合、介入帧、动作来源和环境成功回执。

成功恢复段及其原前缀形成监督轨迹，提示解释该段实际做什么。标记绘制、坐标变换和模型输入与第一主干共用。

## 5. 离线教师与在线指挥

**采数据时**，agent 可写程序、调用几何工具，提供成功的动作答案。**训练后执行时**，agent 给点和文字，由 π0.5 产生动作。两者是不同阶段的角色。

按当前策略失败补示教属于失败驱动/DAgger 式数据聚合，用动作答案更新参数属于 SFT。Recova 的独立恢复策略、RoboEvo² 的偏好训练与 RL 分支在后续按需要选用。[Agentic-Teacher](https://arxiv.org/html/2611.17394v1) · [Recova](https://arxiv.org/html/2610.01178v1) · [RoboEvo²](https://arxiv.org/html/2611.34675v1)

## 6. 在工程树中的顺序

先接通提示、完成专家 SFT，随后让当前策略产生真实失败，按上述流程生成恢复示教并继续同一种 SFT。新的恢复类别由实际失败和原文可复用方法决定，agent 教师优先调用现有工具。
