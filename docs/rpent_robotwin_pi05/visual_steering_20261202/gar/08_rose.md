# RoSE 把引导给在了哪里

[GAR 首页](README.md) · [Kimodo 等条件接口](01_constraints.md) · [抽屉示教实测](05_data.md) · 2026-12-18

**RoSE 先把关键点和轨迹写进动作表，再把局部表格压成一个条件向量。** 它还单独测了在每次去噪时写回指定动作的方法。GAR 可以保留动作表，让每个未来时刻直接读取自己的已知关节值，免去把整段压成一个向量的步骤。[正文 §3](https://arxiv.org/html/2610.23002v1#S3) · [附录 §3.1–3.6](https://arxiv.org/html/2610.23002v1)

## 同一句「把左手放到抽屉中央」

|步骤|RoSE 论文|GAR 抽屉首版提案|
|---|---|---|
|定义动作|一行 7 个数。末端 XYZ、三个姿态分量、夹爪。实机 Franka 输出绝对末端指令。|一行 14 个数，左右各六个绝对关节目标和一个夹爪值。原 π0.5 内部仍为 32 维。|
|给一个点|指定任务进度和末端 XYZ，姿态与夹爪可留空。图上点先转成动作坐标。|先用持物变换、工具朝向和逆运动学求出左臂六个角。只填对应时刻的左臂，右臂和夹爪仍由模型生成。|
|给一段路|在多行指定若干列，已给数值和可见性掩码组成一张表。|工具生成若干路点，逐点用前一关节解选连续分支。单独指定松手时刻。点和轨迹共用同一接口。|
|对齐时间|另训进度网络，从图像和本体状态估计进度，在整条参考上截出含过去和未来的局部窗口。实机窗口 32 步。|先用夹持、实际拉开、到达柜口等现场状态更新阶段，再把相关目标排入接下来 50 步。|
|输入去噪器|整个局部窗口的值和二值掩码经二维卷积、池化、投影得到 **一个 128 维向量**。与视觉、本体特征拼接，用来生成一整块动作。|每个动作位置直接填自己的已知值，保留其他位置的带噪动作。让当前动作位置同时读到已给哪些维。继续用原动作专家建模相互影响。|

关键区别在坐标和压缩方式。XYZ 目标可能有多种腕部方向与关节解。给定六个角也给定了工具朝向，需把上游主动决定的约束和逆解自动补出的信息分别记录。首版优先用工具能给出完整目标姿态且可达的场景。

## 论文中的两种执行方式

**常规 IP。** 从示教中抽点、轨迹、姿态、夹爪等结构化条件，另有完全空和随机揭示若干标量两类。LIBERO-10 先练随机掩码，再练结构化混合。对完整动作块进行扩散加噪，网络预测噪声。已知和未知位置的误差分别加权。掩码标记上游给了哪些值，能区分“明确要求关节为 0”和“此处没有要求”。[正文 §3.1–3.4](https://arxiv.org/html/2610.23002v1#S3)

**IP-RePaint。** 每步先得到模型提案，再把参考值加到相同噪声水平写回已知位置，最后一次写回干净参考。表 1 单列该方法，正文 §4.2 说明它直接应用于已有 DP 和 DiT。ManiSkill 上常规 IP 成功率 92.67%、控制误差 0.023，IP-RePaint 为 80.04%、0.014。两行训练方式不同。硬写回能保证给出的指令值，物理上是否到达还看碰撞与控制器。[正文 §3.5](https://arxiv.org/html/2610.23002v1#S3.SS5) · [表 1](https://arxiv.org/html/2610.23002v1#S4.SS2)

**最值得借的是时间对齐。** 同一份 PickCube 权重、100 局，按总步数比例取参考成功 67 局，按估计进度取参考成功 83 局。对抽屉来说，抓空后还没拿稳，即使时钟已经走到放置阶段，也不应发松手指令。论文的控制误差取整条轨迹上离参考最近的点，可能漏掉过早或过晚。GAR 另报指定时刻的误差、实际夹持、柜沿接触和成功率。[补充表 6、补充 §2.3](https://arxiv.org/html/2610.23002v1)

## 目前能复用的源码

- [RoSE 作者组织](https://github.com/robotic-spatiotemporal-editing)本次可见一个项目网页仓。[网页源码](https://github.com/robotic-spatiotemporal-editing/rose.github.io/blob/main/index.html#L70-L88)中的 GitHub 与 Hugging Face 入口均禁用。上面的模型结构依据论文和附录。
- [Kimodo 的 concat 模式](https://github.com/nv-tlabs/kimodo/blob/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954/kimodo/model/twostage_denoiser.py#L90-L95)在动作原位放入已知值，并在特征末尾拼入二值掩码。[训练期 RTC](https://github.com/Physical-Intelligence/real-time-chunking-kinetix/blob/9296f31d62d5bfeb5779dcb2f9bcf71ca37f448b/src/model.py#L253-L263)展示已承诺的干净前缀与只学习后缀的损失。前者提供逐维接口，后者提供已知位置不计损失的参照。
- 抽屉版如果选硬锁，训练与推理每步都把已知项填在原动作位置，流匹配只监督有效且未指定项。保留[原输入投影](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/pi0_pytorch.py)，另给 14 位掩码留出输入列，避免覆盖模型原有的维度。对照[训练流方向](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/pi0_pytorch.py)与[真实推理入口](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/8ae2d21d1d58240b7edd9c80783e76083f60b20b/rlinf/models/embodiment/openpi/openpi_action_model.py#L1233-L1244)。这是本地设计建议，尚未训练。
