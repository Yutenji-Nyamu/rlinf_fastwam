# 188–189 基座筛选备忘

## 版本状态

187、188 继续以 π₀.₅ 为主。X186 的历史排期与断点已归档，退出运行队列。保留本页模型和链接供 189 选型，优先核 LingBot-VLA EEF 的动作计算，轻量对照 MiniCPM-RobotManip，不增加本轮用卡。

12 月 31 日。保留 π₀.₅ 主线，X186 继续暂停。用户希望找到公开 RoboTwin 2.0 权重、轻量、双臂末端输出、保留引导数值的动作生成方法。这四项分开核对，项目影响力与五题表现也分开看。没有增加 GPU 作业。

## 先看推理公式

现有 π-GAR 在有提示的坐标上用提示值替换噪声，再减网络估计的修正。改变目标时，除非网络把变化抵消，数值差会部分保留。X186 的 GAR 把提示送给网络，再整段预测位置。它能自主操作，但本项目的局部改线题表现弱。[同图实测](mechanism.md)

流匹配、末端输出和服从引导是三个不同条件。速度场提供了可复用的更新公式，仍需训练时和推理时以相同方法把提示写入对应坐标，并使网络学会在目标附近平滑补全。末端控制还要验证姿态约定、夹爪与实际执行时间。

## 候选及排除理由

|候选|核到的事实|建议|
|---|---|---|
|LingBot-VLA，RLinf 发布的 EEF 版|公开权重约 4.20B，带独立 robotwin_eef 归一化。RLinf 同族实现从速度场恢复动作，使用 x₀ = xₜ − t·vₜ。上游有 RT2 评测。|首个结构候选。与 π 同量级。先对齐 EEF 专用部署的维度、归一化和坐标，不能把通用关节适配器直接套在 EEF 权重上。|
|MiniCPM-RobotManip|公开权重约 1.54B，RT2 双臂绝对末端，80 维向量中每臂占 10 维，默认 30 步。每轮把噪声与上次动作混合后重新预测动作。|轻量候选。若要保留指定值，需改动作输出和训练目标，再适配 160 步。仅换权重不能解决 X 的问题。|
|名字含 deltaeef 的第三方 π0.5|公开仓 Myungkyu/pi05_robotwin_deltaeef_b128_60k 的说明写的是 14 维绝对关节目标。|仓名与模型卡不一致，先排除。|
|RDT2-VQ 的第三方 RoboTwin 版、SEM Tiny|前者声明流匹配，配置 14 维、24 步，缺少双臂末端证据。后者为放空杯单题。|均不按已验证五题末端候选安排。|

[RLinf EEF 权重与用法](https://huggingface.co/RLinf/LingBot-VLA-RoboTwin-EEF-ckpt1500) · [RLinf 动作头](https://github.com/RLinf/RLinf/blob/main/rlinf/models/embodiment/lingbotvla/lingbotvla_action_model.py#L845-L867) · [LingBot-VLA 上游](https://github.com/robbyant/lingbot-vla) · [MiniCPM 模型](https://huggingface.co/openbmb/MiniCPM-RobotManip) · [官方 RT2 接口](https://github.com/OpenBMB/MiniCPM-Robot/blob/main/MiniCPM-RobotManip/evaluation/robotwin/README.md) · [迭代公式](https://huggingface.co/openbmb/MiniCPM-RobotManip/blob/main/action_head.py#L370-L387) · [π0.5 说明](https://huggingface.co/Myungkyu/pi05_robotwin_deltaeef_b128_60k) · [RDT2 第三方权重](https://huggingface.co/zaleni/RDT2-RoboTwin) · [SEM Tiny](https://huggingface.co/HorizonRobotics/SEM-RoboTwin-Tiny)

## 投入顺序建议

1. 先把 187 的损失和同景服从问题拆清。要单独研究关节与末端的影响，保留 π 的图文网络、基座及更新公式，在同一训练池对比 π 关节头与适配的 π 末端头，后者需重新训练。
2. 确认首选候选的发布权重和官方末端控制链，先查五题同景自主基线和速度，再做 GAR 短训，报告 48 对的定位与轨迹响应。无 GAR 接口的原模型不能直接计入跟随测试。
3. 同一基座内统一执行器。X 快速版固定物理时长试验暂存。比较单局执行、推理、Astra 和训练吞吐，分开报告，避免用小模型参数量代替端到端速度。
