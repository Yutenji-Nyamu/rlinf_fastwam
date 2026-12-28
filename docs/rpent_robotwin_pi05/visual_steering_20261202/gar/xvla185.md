# 185 · 用 182 五题训练 X-VLA 版 GAR

[185 计划](plan185.md) · [下轮讨论](review184.md) · [方法候选](methodnext182.md) · [183 抽屉实测](baselines183.md) · [五题数据](four182.md) · [182 引导](method182.md)

**讨论稿，未开训、未排期。** 建议从 183 已跑通的 [X-VLA-RoboTwin2 权重](https://huggingface.co/2toINF/X-VLA-RoboTwin2)继续训练，沿用[已核验版本](baselines183/environments.json#L71-L73)。五题沿用 182 的 2,713 条完整轨迹、599,683 个可抽起点。先按 X-VLA 原生 30 步训练，重新取窗口、生成绝对末端动作和引导。若首要问题是同一起点的 18 对握把，直接讨论 50 步版，理由见下表。

## 30 步能回答什么

以抽屉 104 号为例。原观测在第 72 步，两个右手目标在第 106 步，距观测 34 步。30 步只到 102，50 步可以同时观察第 34 步的分叉和第 47 步的汇合。目标的 **41.61 mm** 间距来自示范关节指令做正运动学后的工具中心，复算实测轨迹时另列对应间距。[原始目标](follow-pool154.json#L321) · [逐步复算](methodnext182.md) · [结果表](evidence/compare170_182.csv)

按[近端 93 对](follow-pool154.json)每行的 `events[0]` 和[原评测取点](pairs182.py)复算。表中是原起点的目标覆盖数。

|目标|在窗口中的步号|30 步|50 步|
|---|---:|---:|---:|
|抓取|27–30|18/18|18/18|
|握把|32–44|0/18|18/18|
|搬运|16–23|34/34|34/34|
|放置|13–21|18/18|18/18|
|重抓|24|5/5|5/5|
|合计| |75/93|93/93|

五题原来共 778 组，50 步覆盖 434 组，160 步覆盖全部。[五题统计](coverage182.md) 新窗口要重建[分叉采样范围](pool182.py)和[中继点](manifest158.py)。保留两支共享画面与状态的起点。原目标在窗外、窗内已分开时，取窗内能区分两支的真实姿态作中继，单列结果。若窗内仍完全相同，就不给分支目标。这样也能处理原抽样下界 `目标步 − H` 晚于最后共同起点的情况。

## 训练数据怎么接

保留[五题均抽](coverage182.md)，每题内正常、恢复、快、小心、高抬各约 16%，follow 约 20%。保留原文字、风格和顺序处理、接管点及有效终点。每个起点只读当下头、左腕、右腕 RGB，按 [X-VLA 训练预处理](https://github.com/2toinf/X-VLA/blob/main/datasets/dataset.py#L72-L103)缩放至 224²、ColorJitter 和归一化，用[原分词器](https://github.com/2toinf/X-VLA/blob/main/models/processing_xvla.py#L69-L92)编码。图文特征需重算。

|来源|如何得到 X-VLA 所需的末端位姿|
|---|---|
|250 条原专家|回到原 HDF5 读取双手 `endpose` 和开度。[182 提取器](episode182.py)只将关节序列导出到 `q.npy`，先按帧号对齐。|
|新四题 1,909 条派生轨迹|从 [execution.npz](record182.py) 的 `robot` 读实测双手 TCP 位姿，前 12 维为实测关节。取同帧 `q` 第 6、13 列开度（从 0 编号）。`w` 只含位置。|
|抽屉 554 条派生轨迹|按源检查已有记录。[旧采集](dense158.py)及[顺序采集](order181capture.py)只在相应物理记录中保留 TCP 位置。缺实测朝向时可回放原动作补状态，沿用原图。|

建议主线按 [RT2 采集](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/_base_task.py#L436-L447)用实测末端。若要全池直接从已有 14 维指令离线转换，可用[同一双臂运动链](variant182.py#L7-L33)做 FK，得到**指令末端**。先在有实测的同一段比较位置、旋转和控制器追踪，再决定是否全池统一用指令版。引导和监督始终取同一条分支、同一种标签。

1. **物理坐标。** [RT2 的 EE 与 TCP](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/robot/robot.py#L518-L564)朝向相同，沿手的局部 x 轴差 12 cm。用真实旋转算 `p_EE = p_TCP − R·(0.12,0,0)ᵀ`。世界坐标以米表示。原生 EE 跳过这步。
2. **网络编码。** 按[官方读取器](https://github.com/2toinf/X-VLA/blob/main/datasets/domain_handler/simulations.py#L124-L147)和[183 编解码](baselines183/xpolicy.py)，左手在前，每手为位置 3、旋转 6、闭合度 `1−开度` 1。物理旋转按 RT2 的 wxyz 求解。送模型时保留 RT2 四元数原槽序，像[原客户端](https://github.com/2toinf/X-VLA/blob/main/evaluation/robotwin-2.0/client.py#L64-L79)一样直接送入 SciPy 默认接口，取矩阵前两列按行交错展平。两种矩阵用途不同，12 cm 平移只用物理旋转。
3. **窗口。** [官方 RT2 读取](https://github.com/2toinf/X-VLA/blob/main/datasets/domain_handler/base.py#L124-L157)按名义 30 Hz 取 1 秒，[第 0 项作状态](https://github.com/2toinf/X-VLA/blob/main/datasets/utils.py#L82-L99)，其后 30 项作目标。完整窗对应 t+1 至 t+30。官方跳过最末 10 个起点及首步静止样本，短尾插值至 30 项。GAR 建议遵循[原控制步](readfour182.py#L35-L42)，保留短尾，补齐位禁用引导和损失。扩窗时同步延长实际步数，避免把 160 步挤进 30 步，或只改输出数而把 1 秒插成 160 点。

## 模型和损失怎么改

沿用 [RT2 域 6](https://github.com/2toinf/X-VLA/blob/main/datasets/domain_config.py#L37-L47) 的已有软提示和动作编解码器。[原模型](https://github.com/2toinf/X-VLA/blob/main/models/modeling_xvla.py#L135-L198)用 `xτ = τε + (1−τ)A` 构造带噪动作，直接预测干净动作 A。建议保留这一训练目标和时间采样。每次读取当前 20 维状态，迭代 10 次得到同一段 30×20 的动作。若只测推理提速，先对同一权重改成 1 次。若复现 182 一步训练，训练时也固定 τ=1，单列权重。

- **引导入口。** 沿用[语义优先抽点](guide182.py)，普通样本 10% 空条件，最多 20 点、数量衰减 0.74。按左臂、右臂、左爪、右爪分组选，再扩到 9、9、1、1 个对应位置。先做 X-VLA 原预处理，再把带噪动作指定格换成干净目标。原预处理会清零状态和动作的两爪，提前写爪目标会丢失。每次迭代都注入，输出由模型自己预测。
- **新增参数。** 给[原动作投影输出](https://github.com/2toinf/X-VLA/blob/main/models/transformer.py#L329-L361)加一个零初始化、无偏置的 20→1024 掩码投影，共 20,480 个参数。空掩码时原路径不变。保留指定值为零的标记。
- **监督。** [原损失](https://github.com/2toinf/X-VLA/blob/main/models/action_hub.py#L94-L148)为 500 × 两手位置 MSE 之和 + 10 × 两手旋转 MSE 之和 + 两爪 BCEWithLogits 均值。先保留每手每项的归约比例，再套 182 的有效位和目标邻域权重 1.25、1.75、2、1.75、1.25，重叠取最大。建议每手每项在每窗内按有效权重和归一化，再批平均。全有效且无引导时还原原损失。X-VLA 已直接监督绝对末端，协作段相对位姿和视觉辅助留作独立选项。

## 更新哪些参数，怎样比较

**第一版建议按 X-VLA 的 RT2 配方。** [论文附录 H 表 9](https://arxiv.org/html/2510.10274#A8)给出全局批量 128、60,000 次更新、BF16、AdamW（β 为 0.9、0.95，权重衰减 0.01）、主学习率 1e−4。前 1,000 步只更新软提示、动作编解码器，GAR 同时更新新掩码投影。随后 1,000 步预热进入联合训练，包括图文骨干。VLM 和软提示较低的学习率参考[公开示例](https://github.com/2toinf/X-VLA/blob/main/README.md)取主率的 0.1 倍。[训练代码](https://github.com/2toinf/X-VLA/blob/main/train.py#L139-L157)默认关闭余弦调度，关闭时跳过预热，需显式接好。以上是基于 RT2 权重续训的建议预算，合计 768 万窗口，182 为 640 万窗口。若沿用 GAR 冻结图文骨干，另记为冻结版。

1. **先固定原权重和控制器。** 复用 [183 原入口](baselines183/xrun.py)。首次取实测 EE，下一段用上次下达的末端姿态及新图。解码为双手共 16 维，闭合概率大于 0.7 时闭爪，按 `action_type='ee'` 执行。[183](baselines183.md) 的 8 号题库原句和 0 号官方短句已成功，0 号原句未通过。五题比较使用相同题库原句与[各题步数上限](protocol181.md)，解除演示脚本 10 块上限。
2. **分清训练数据和引导收益。** 原权重、同池同预算普通微调、同池 GAR 分开。GAR 同一权重用同图、状态、文字、噪声，对比无目标和两个分支目标，分别看 TCP 位置、朝向、目标前后连续性及闭环成功。先用原 10 次推理，再单列一步版。反应式预演也要按 EE 控制器重放，原关节指令预演不能直接判定 EE 命令。
3. **长窗单独比较。** 按[权重配置](https://huggingface.co/2toINF/X-VLA-RoboTwin2/blob/main/config.json)和[视觉特征拼接](https://github.com/2toinf/X-VLA/blob/main/models/modeling_florence2.py#L2363-L2425)推算，224² 三视角各 7×7+1 个特征，语言 50，动作 160 时位置表使用 360/512 项，32 个软提示随后追加。扩窗会移动图文所在的绝对位置。可保留原图文位置，新增动作另分位置，再做对应长度训练。
