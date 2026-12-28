# 185 · X-VLA 版 GAR，五题联合、160 步、一次生成

**185 最新进度**　已替换原抽屉单训及评测，实配见[训练](x185/train.md)、[评测](x185/eval.md)及[总批量](batch185.md)。下文保留原始设计依据。

[185 计划](plan185.md) · [方法候选](methodnext182.md) · [183 抽屉实测](baselines183.md) · [五题数据](four182.md) · [引导原理](method182.md)

**从 [183 已接通的 RT2 权重](baselines183/environments.json#L71-L73)直接进入五题 160 步训练。** 训练和推理都用一步。每次看当前三张图、任务文字和双手状态，可选加若干时刻的姿态或开合要求，一次给出未来 160 个控制步。原生 30 步只作来源说明。本文为设计和本地核对，未启动训练或评测。

|归属|沿用什么|
|---|---|
|X-VLA|[域 6](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/datasets/domain_config.py#L37-L47) 和原软提示、Florence 图文编码、动作 Transformer、绝对末端动作、直接预测干净动作、分项损失、分组优化与末端控制器|
|GAR|五题原始示范和派生轨迹、时钟与抽样、引导和风格、掩码、邻域加权、一步生成、分支对照、反应式预演与闭环评测|
|两者的接口|关节指令转末端，目标和掩码换成 20 维，迁移位置编码，给原动作投影增加掩码信息，预演和执行统一用末端命令|

## 为什么直接用 160 步

按[五题逐组记录](evidence/follow185.csv)在原观测处复算 `slot ≤ 窗口长度`，共 778 组。30、50、100、160 步分别覆盖 **159、434、554、778** 组，14 组恰在第 160 步。原生 30 步连 [18 对近端握把](follow185.md)都未覆盖，目标位于第 32–44 步。

例如抽屉 104 号，观察第 72 步，要求右手在第 106 步经过 A 或 B。第 34 个动作对应数组第 33 行，写入右臂 `[33,10:19]`。示范的两个工具中心（TCP）相距 **41.61 mm**，约第 47 步又汇合。对照时只换目标，看分叉时能否拉开、随后能否合拢。[逐步记录](when185.md) · [原关节模型对照](evidence/compare170_182.csv)

## 一条样本怎样变成末端动作

1. **取数。** [2,713 条完整轨迹、599,683 个起点](four182.md)均可沿用。按[原时钟](readfour182.py#L35-L42)取第 t 帧的头、左腕、右腕 RGB 及 `q[t]`，标签取 `q[t+1:t+161]`。恢复只学接管到交回，超出终点的格子填末值，有效标记为假，不选引导、不计损失。替换[官方 1 秒重采样](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/datasets/domain_handler/base.py#L124-L157)，保留 160 个实际控制步。[182 抽样](coverage182.md)平均有效 108.15 步。
2. **统一物理点。** 建议五题状态、监督和分支目标用同一份关节指令，通过[双臂正运动学](variant182.py#L7-L33)得到世界坐标 TCP，再按 [RT2 定义](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/robot/robot.py#L518-L564)换成末端参考点（EE）。两点朝向相同，`p_EE = p_TCP − 0.12 × R物理[:,0]`，单位米。真实旋转按 RT2 的 wxyz 顺序求。手绕世界 z 转 90°，就要沿世界 y 减 12 cm。已有 EE 直接用。
3. **编码。** [X-VLA 读取器](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/datasets/domain_handler/simulations.py#L124-L147)按左右手各 10 维排列，每手依次为位置 3、旋转 6、闭合度 `1−开度`，两爪开度取原 q 的第 6、13 列（从 0 起）。按[原客户端](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/evaluation/robotwin-2.0/client.py#L64-L79)和[183 编解码](baselines183/xpolicy.py)，网络端保留 RT2 四元数原槽序直接交给 SciPy 默认 xyzw 接口，把所得矩阵前两列按行交错展平。这个矩阵只用于网络。解码先正交化两列，再按对应槽序还原给 RT2，物理位移与评测始终用真实旋转。

[原模型读取](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/datasets/domain_handler/simulations.py#L124-L147)使用实测 `endpose`。此处选指令 EE 是为保留原 182 的分支定义。核对追踪时，250 条原专家查原 HDF5，新四题 1,909 条派生轨迹查 [execution.npz](record182.py) 的 `robot`，前 12 维是真实关节，后接双手 TCP 位姿，`w` 只有位置。抽屉 554 条派生轨迹中[旧记录](dense158.py)缺实测朝向的部分可回放补齐。指令与实测分开报。

## 160 个动作如何装入原模型

- [图像](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/datasets/dataset.py#L72-L103)沿用 224²、原归一化与训练时 ColorJitter，[文字](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/models/processing_xvla.py#L69-L92)补齐或截到 50。按[权重配置](https://huggingface.co/2toINF/X-VLA-RoboTwin2/blob/main/config.json)和[特征拼接](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/models/modeling_florence2.py#L2363-L2425)复算，视觉边长 224→56→28→14→7，每路 49+1 个特征。头图和文字 100，双腕 100。
- [原绝对位置表](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/models/transformer.py#L329-L361)长 512，宽 1024。动作在前，图文在后，共用 360 行，之后追加 32 个软提示，送入 24 层、16 头的 Transformer 共 **392 个位置**。配置和运行时的 `num_actions` 同时设 160。
- 建议载入后先复制旧表 P，再用旧动作行 0–29 沿时间线性插值初始化新动作行 j，旧表取值坐标为 `29j/159`。旧图文 `P[30:230]` 原样移到新表 `[160:360]`，其余行保持。CPU 用行号核对了插值两端和全部 200 个图文位置。用 3 条模拟输入做 NumPy 投影与拼接，动作特征、合并序列、解码结果分别为 `[3,160,1024]`、`[3,392,1024]`、`[3,160,20]`。
- [同观测换目标](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/models/modeling_xvla.py#L105-L133)可共用 Florence 输出。若图文冻结且输入固定，按 [182 的 610,809 个唯一输入](cacheaudit182.md)估算，BF16 的 200×1024 特征约 233.01 GiB。随机增强改变图像时重算。[后续联合注意力](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/models/transformer.py#L120-L141)中图文也看动作，改目标后重算这些层。

## 训练和推理共用一次动作前向

1. **抽样。** [五题均抽](coverage182.md)，题内正常、恢复、快速、小心、高抬各约 16%，follow 约 20%。[原采样器](pool182.py#L130-L152)对 follow 先均抽场景操作组再均抽分支，一半从指定区间取起点，一半从全段取。恢复有 25% 固定接管首帧，其余均抽。四种[风格文字](dataset182.py)有 5% 去掉风格词，恢复、follow 不加风格词。[每个普通窗口](guide182.py)有 10% 无点，非零点数 k 的概率正比于 `0.74^(k−1)`，上限 20。先保分支必选点，再取语义事件、真实手臂中间姿态。当前窗口内优先原目标，窗外才用已有中继。
2. **掩码。** 按时刻和左臂、右臂、左爪、右爪四组先抽点，再按 `[0]×9 + [2] + [1]×9 + [3]` 展开成 `M[B,160,20]`。左臂占 0–8，左爪 9，右臂 10–18，右爪 19。本地调用 `guide182.choose`，将每组原目标设为必选，778 组全部选回，左臂 461、右臂 317，合计 7,002 个必选分量，均未碰到爪位。
3. **注入与预测。** [原模型](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/models/modeling_xvla.py#L135-L198)从 `xτ = τε + (1−τ)A` 直接预测干净动作 A。GAR 训练和推理都固定 **τ=1**，从噪声开始。[原预处理](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/models/action_hub.py#L137-L148)先清零状态和噪声的两爪，再用 `where(M, G, x)` 写入指定目标，保留显式指定零值的标记。动作 20、状态 20、时间 32 走原 72→1024 投影，叠加无偏置、零初始化的掩码投影 20→1024，新增 **20,480 个参数**。一次预测 160×20，目标格也由模型预测。
4. **监督。** [原损失](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/models/action_hub.py#L94-L136)为两手位置 MSE 之和乘 500，加两手旋转 MSE 之和乘 10，加两爪 BCEWithLogits 的均值。只在受控维度叠加 [182 邻域权重](method182.md) 1.25、1.75、2、1.75、1.25，重叠取最大，无效位为 0。每手每项按窗内有效权重和归一化，再做批平均。全有效且无引导时还原原损失。
5. **强度。** 默认目标与风格强度都取 1，直接用有条件输出。单独调目标时，固定文字和噪声，以无点 U 和有点 C 算 `U+g(C−U)`，再做爪概率和旋转解码。[风格强度](cfg152.py)只换文字，保持目标。额外分支和反应式重算分别计调用。

## 训练参数与评估

[论文附录 H 表 9](https://arxiv.org/html/2510.10274#A8)的 RT2 配方为全局批量 128、60,000 次更新，BF16、AdamW、β=(0.9,0.95)、权重衰减 0.01、主学习率 1e−4。建议沿用这一预算，共 768 万窗口，182 为 640 万窗口。若做等样本对照，批量 128 对应 50,000 次更新。

- **冻结范围。** 建议首版沿 GAR 182 全程冻结 Florence，设为评估模式并关闭其梯度。前 1,000 步更新域 6 软提示、动作编解码器和新掩码投影，随后用 1,000 步预热开放动作 Transformer、图文投影和位置表。软提示按[公开示例](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/README.md)取主率的 0.1 倍。原 X-VLA 后段还会开放 Florence，若沿此配方则图文学习率也取 1e−5。[训练脚本](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/train.py#L104-L157)需显式将新投影加入动作组，禁用余弦时默认跳过预热，冻结组保持零更新。
- **执行。** 另接 [183 推理](baselines183/xpolicy.py)和[控制器](baselines183/xrun.py)，首段用实测 EE，后续用上次实际下达的姿态和新图。推理迭代由 10 改 1，同时解除演示脚本的 10 段上限。输出从 160×20 解为 160×16，爪概率大于 0.7 时闭合，按 `action_type='ee'` 执行。[反应式预演](preview182.py)和[实际执行](rollout182.py)都走同一 EE 控制器，重算只用最新观测和已执行前缀。
- **对照。** 183 原权重保留作迁移参考。同池、同预算、同样一步 160 步的普通微调与 GAR 分开。GAR 在 [778 组](follow182.py)上固定图、状态、文字和噪声，比较无点、A、B。将 EE 转回 TCP，位置报毫米、旋转报角度，分别看指定时刻响应、非指定段和双手协作。五题各 192 个固定初景，共 960 个，单列 [182 池外 696 个](splits182.md)。同权重分开报自主与反应式，沿用[原句、各题步限和稳定性判定](protocol181.md)，风格对照沿用[182 终评](plan182.md)。
