# 183 · 四个模型如何跑同一个 RoboTwin 抽屉现场

[五题实验](plan182.md) · [192 局题库](protocol181.md) · [下轮设计](later182.md)

## 快速导读

四个基线各找一个稳定通过的抽屉例。看原句和原权重用 **X-VLA 8 号**。看代理如何把指令编成双臂动作，选 **Fast-RUA 0 号**。看每次都重新观测再给增量，选 **PEAR 0 号**。后三种移植涉及不同的相机测量、示例或拟合条件，表中逐项列明。

|需要核对|建议先看|
|---|---|
|成功是否真实|[相机、轨迹和官方判分证据](baselines183/cases.json) · [从原始文件独立复算](baselines183/evidence.py)|
|失败和诊断|[实况失败](baselines183/trials.json) · [CPU 首图试跑与局部检查](baselines183/previews.json)|
|怎么接入|[环境与校验清单](baselines183/environments.json) · [任务复位和状态](baselines183/rtcase.py) · 文末复跑入口|

## 试验边界

从冻结的 put_object_cabinet 中找各模型一个完整成功例。沿用 clean 配置、场景和判分，优先选 0 号魔方。物品必须进已打开的抽屉并充分松手。记录首次官方成功、当步结果、再静置 200 个物理小步后的结果。所选现场可能兼作适配示范，逐例标注。这里不估计 192 局成功率。

- 复位核对 [rtcase.py](baselines183/rtcase.py)。192 个种子和逐景信息的摘要为 `04b6953956d718cbc7c6c6b147bfa02be246da4bc11c9083ea374fa03f6fad8f`。保留每次真实输入、响应、动作、终态和物理判分，单列官方提示和题库原句。
- 同一任务有重复文字。题库中 training_episode 指向文字来源，动作要按 seed 反查 training.json。0 号文字来自第 36 条，动作来自第 0 条。检查过 0、8、46、53、61、340 六个现场的专家回放，六个均成功且静置稳定。
- 大权重和原始帧保留在实验服务器。Git 只保存接入代码、版本、逐例轻量证据和说明。主训练只在已保存完整断点的换段时间借卡做限时测试。若需要拟合，安排在联合终评后、单任务前。

## 已实测的模型闭环

|模型与配置|初景|首次通过|再静置 200 小步|动作来源|
|---|---|---|---|---|
|X-VLA 题库原句|8 牌盒|233 步|通过|RT2 公开权重，8 次推理|
|X-VLA 官方短指令|0 魔方|251 步|通过|RT2 公开权重，9 次推理|
|X-VLA 题库原句|0 魔方|300 步内未通过|未通过|相同权重与同序噪声|
|Fast-RUA 无程序示范，现场标定|0 魔方|258 步|通过|发布权重，开局 1 次生成|
|Fast-RUA 另附异景示范|0 魔方|265 步|通过|发布权重，开局 1 次生成|
|PEAR，现场标定和 340 号示范|0 魔方|266 步|通过|发布权重，11 次实况决策|
|PEAR，现场标定无示范|0 魔方|282 步未通过|未通过|发布权重，14 次实况决策|
|Ora 发布权重，RT2 适配|0 魔方|各 400 步未通过|未通过|两套输入坐标各比较立即执行、延迟五步|

[成功记录](baselines183/cases.json) 可核对题库摘要、指令、控制步数、原始证据摘要和终态。保留三相机从复位起每一步的画面。0 号使用作者的 `put object cabinet`，右手拉出抽屉 166.81 毫米，魔方稳定后相对目标的水平偏差为 −9.30、+6.72 毫米，左夹爪开度 85%。初景在原专家集内。同场的长指令在第 210–300 步间停在柜沿外。换用 8 号题库原句，牌盒完整通过，静置后两轴偏差 −17.74、+28.93 毫米。每种提示一旦通过就停止继续试种子。

## 固定的来源

|模型|上游代码|发布权重|本项目接口|
|---|---|---|---|
|X-VLA|[RoboTwin 客户端](https://github.com/2toinf/X-VLA/blob/e43cebae92628eb667f4c8b273bffd85e0127c0f/evaluation/robotwin-2.0/client.py)|[X-VLA-RoboTwin2](https://huggingface.co/2toINF/X-VLA-RoboTwin2/tree/a157c580cfe6f9f445614490f3bec1b2f9ef9f18)|[模型](baselines183/xpolicy.py) · [闭环](baselines183/xrun.py)|
|Ora|[动作接口](https://github.com/amazon-far/Ora/tree/271f4018608ea1419305c42513d46b7802dfeba5/ora/models/qwen3_5_action)|[Ora-BF16](https://huggingface.co/Amazon-FAR/Ora-BF16/tree/88b958391af7f29bcbbd166727d104d45391b713)|[前缀和输出](baselines183/orapolicy.py) · [五步闭环](baselines183/oralive.py)|
|PEAR|[状态与动作](https://github.com/mit-han-lab/pear/blob/78dd35ea0d22f482785fc0a437306631407d8364/pear/envs/robodojo/controller.py)|[Qwen3.8-27B-PEAR](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR/tree/65176e435e5fa80a059ebfafaf8215e6ad00a83e)|[厘米、弧度和夹爪宽度增量](baselines183/command183.py)|
|Fast-RUA|[RoboTwin 工具](https://github.com/roboterax/Fast-RUA/tree/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/harness)|[Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL/tree/5b1079a212feeb20c649c516d46acc64227d5a44)|[工具提示](baselines183/ruaprompt.py) · [闭环](baselines183/agent.py)|

## 工程取舍

1. **X-VLA** 使用上游 RT2 domain 6、10 次去噪、30 步末端命令，与原版对照两臂旋转列顺序和开度。按原客户端保留上次命令作为下段位姿输入。网络和仿真分别在独立 Python 进程运行。
2. **Ora** 复用发布方相机次序、输入构造、量化统计和 FSQ 编解码器。一次生成 5 个符号，逐个限制在动作词表，再还原为相对观测时刻的两臂动作。基座坐标作刚性转换，夹爪开合方向取反，用实测机器人做正逆运动学。比较立即执行和保留 5 步偏移。
3. **PEAR 与 Fast-RUA** 共用 [双臂运动工具](baselines183/tools183.py)。RT2 已经把关节坐标转到腕部连杆坐标，因此不用再次绕工具轴旋转半圈。TCP 离腕部 120 mm，夹持点取 143 mm。PEAR 按 RT2 更换夹持点与结束条件。Fast-RUA 限定为可审计的运动调用，不执行任意生成的程序。原始照片和相机测量提示分开记录。[标定](baselines183/calibration.py) 使用已有 32 张固定背景、头相机与 [RGB 物品定位](vision108.py)，不把物理真值传给模型。
4. **运行与存储** 共用项目的 GPU 与渲染绑定，模型依赖仅追加到独立子进程。分片续传，按上游哈希校验。训练盘不放大权重。每次切回检查旧入口、当前段和新的双卡存档。

### 主训练交接与存储

[五次交接记录](baselines183/intermissions.json) 的计时从主训练完整存档交卡到双卡测试进程全部退出。原入口在短测开始前还原。服务加载、取图、推理、渲染和验证包含在短测时间中。合计 1,443.47 秒，约 24 分 03 秒。训练自己的换段、缓存预建另计。

|试跑|借卡前双卡存档|占用|接回后首个存档|
|---|---:|---:|---:|
|X-VLA|126,500|387 秒|127,000|
|Ora 首次|133,500|281 秒|134,000|
|Ora 对齐 YAM 坐标|140,000|187 秒|140,500|
|Fast-RUA|153,500|234 秒|154,000|
|PEAR|160,000|354 秒|160,500|

四套发布权重共约 124.5 GiB。按分片续传，分别校验发布方的内容摘要。独立快盘存当前要加载的模型，仿真和模型环境分别保留原包版本。已测完的分片按限速复制、目标端校验、原路径保留链接的顺序转到慢盘。没有更改共享 Python 环境。外部查看只用单独编码的小尺寸三机位录像。

## 接口自检，均不算模型成绩

|实验|结果|
|---|---|
|[关节、TCP、逆解回放](baselines183/reference.py)|配对的 6 个种子全部稳定成功|
|[固定参照下的 Ora 往返](baselines183/roundtrip.py)|50 Hz 下，连续开度 2/6，二值 5/6。半速二值 6/6。30 Hz 下连续 1/6，二值 3/6|
|[相机和工具](baselines183/check_transport.py)|给定手写动作顺序，0 号 264 步，340 号 259 步。两种协议各做两次，4/4 稳定|
|输入和权重结构|三套 Qwen 接入器实际读取发布配置。Ora 760 个张量名称和形状对齐，另两个分片索引无缺项|

[感知和物理执行](baselines183/physical.py) · [动作编码](baselines183/oracodec.py) · [实时重建诊断](baselines183/online_labels.py)

### Ora 的反馈为什么重要

将专家关节路线一开始就编码为固定动作符号，执行时改用机器人当下位置解码，0 和 340 都失败。量化误差会逐步积累。改为在收集示范时，每一窗先读真实机器人的当前位姿，再把后续专家目标相对于它重新编码。相同两局分别在第 258 和 256 步成功并保持稳定。仅用于检查标签是否可执行。推理端只允许模型生成符号，不接收目标文件。

### Ora 首次推理和动作误差

[原版机器人动作约定](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/data/robots.py) 中夹爪 0 为开。发布包的 action_config.json 规定预测起点偏移 5 步，每次发 5 步。在 0 号真实复位画面上，冻结模型读取 381 个输入符号，解出 2787、2616、2617、3225、292。输入已生成的相同前缀，逐步重算五次得分，最大差为 0。

抽取 0 号专家操作中的 20 个位置，图像从 640×480 缩至闭环分辨率 320×240。每次给当前三相机、实测姿态和原任务句。比较未来第 10 步双臂 TCP 的三维误差，合计 40 个手臂末点。表中开合二值界限为 0.5。

|动作来源|末点误差中位数|夹爪开合相同|
|---|---:|---:|
|专家动作过一次 FSQ 编码再解码|1.47 mm|37/40|
|用发布模型直接预测|26.05 mm|13/40|

[检查程序](baselines183/openloop.py) · [20 组对照](baselines183/ora20.json)。只用于判断动作表达与模型迁移的差别。模型不接收示范的未来动作。

### Ora 的坐标和真实仿真

初版将 PEAR 工具的两轴方向也用于 Ora，左臂姿态的一维在 52 个示范窗口全部超出了 Ora 训练统计的 1% 到 99% 区间。核查 [YAM 几何和初始关节](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/serving/sglang/omni_yam/data/mujoco/yam/yam_mink_minimal.xml) 和 [原版控制器](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/robot/controllers.py) 后，将 Ora 的输入按夹爪实际方向、基座线及桌面重新标定。YAM 前向初态的局部 x 朝右、y 朝下、z 向前。与 RoboTwin 的动作转换统一以 120 毫米处的 TCP 为基准。保持原有 PEAR 手指垫坐标不变。

复跑初版设置 `ORA_RIG=early`，新版默认 `yam`。[同一批 20 个观测位置](baselines183/ora20_yam.json) 的新版原权重预测，40 个末点误差中位数 29.45 毫米，开合一致 14/40。目标经过编解码仍是 1.47 毫米、37/40。发布网络还需要学习 RT2 里的相机视角与动作对应。

- 初版实测同一 0 号魔方，两条时序各 80 次决策、400 个控制步都没有移动物品。两次复位的首帧与参考的三相机、机器人状态差为零。按原记录复算 800 个关节命令通过。修正 YAM 坐标后又按相同条件跑两次，仍未抓取物体，关节命令也全部能按网络动作复算。[四条发布模型记录](baselines183/trials.json) 留有控制与输入摘要。
- 重新采集的两组专家目标各有 52 个观察窗口，每组 260 个 FSQ 符号。每次以实际状态重编码并物理执行，保持成功后才保留。采集与策略测试是独立复位的场景。
- [重复输入检查](baselines183/oraduplicates.py) 对两条实况示范的当前三相机、机器人状态、任务和已生成符号逐个比对，得到 [520 个不同预测输入，374 种目标符号，0 个冲突](baselines183/distinct.json)。
- [前向核验](baselines183/ora_interface.py) 用冻结网络逐个复算 5 窗共 25 个动作符号的全部候选分数，空增量时与原输出相同。[单题拟合](baselines183/readout.py) 只允许动作词表出口做低秩修正。输入是模型在当前三相机、任务句、双臂状态及已生成符号下的末层特征。推理端没有轨迹编号、步数索引、专家文件或未来目标。
- [逐符号和反解复核](baselines183/oracompare.py) 确认两版立即执行模式各 400 步的首个三机位观察和 TCP 与示范一致。原动作符号再次解码的最大误差均为零。[原权重对照](baselines183/obefore.json)
- 30 Hz 和 50 Hz 是编解码检查的采样网格。实际运行按 RT2 一次 `take_action` 算一控制步，由底层轨迹规划器分配 1/250 秒的物理小步。这里比较 5 个控制步的偏移和立即执行，未将它换算成真机的固定秒数。

### 两类动作工具的差别

- [Fast-RUA 的 RL 通信协议](https://github.com/roboterax/Fast-RUA/blob/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/src/fast_rua/envs/rua_harness/protocol.py) 将一段代码作为 JSON 字符串发送。适配层只解析工具名、数值和简单表达式，按顺序执行运动调用，可在下一轮读到实际状态与相机。保留动作块和参数形式兼容。
- [PEAR 的动作解析](https://github.com/mit-han-lab/pear/blob/78dd35ea0d22f482785fc0a437306631407d8364/pear/agent_loop/tool_parser.py) 取最后一块 JSON。核对左右臂与两个夹爪四组增量。标定提示补上手指竖向夹把和俯抓的坐标约定，两种姿态换算回原工具旋转的偏差小于 0.11°。原始图像模式不提供位置测量值。

### 抓取方向和放置高度

[控制实验](baselines183/reach.py) 用同两款工具、两个初景（0 和 340）的组合，每种改动做 4 次。改变一项几何条件或执行顺序，其他控制保持一致。采用固定测试动作，目的是排除工具自身问题，**不计为模型成功**。[36 条逐次数字](baselines183/reach.json)

|改动|静置后成功|看到的现象|
|---|---:|---|
|先开柜再抓物|4/4|两种顺序均可行|
|坐标四舍五入到厘米|4/4|毫米级小数并非必要|
|夹爪瞄准物品中心|4/4|中心与略高的点都能抓|
|直接斜向物品，略过上方进场|1/4|物品容易被手指推走|
|把手改成水平夹|0/4|抽屉最远只移动 3.21 毫米|
|只拉出 12 厘米|2/4|340 的放置姿态不可达|
|把手臂在柜上方再升高 19 毫米|0/4|四次都触及工作空间边界|
|下探到距托盘 72 毫米|4/4|落点保持稳定|
|横移到托盘上方即释放|4/4|两例都能落入|

由此把三种输入分开记录。raw 只给图像、关节换算的姿态、原指令和接口说明。calibrated 增加相机估计及一般操作提示。fixtures 另给固定场景的可达位置、夹持轴、越沿高度及满行程位置。两种辅助条件都由头相机估计物品和抽屉位置，后者利用已知工作台几何，属于针对任务的适配。工具调用顺序、参数和开合由模型输出。PEAR 的 RT2 移植参照 [PyRUA-Coder §4.1](https://arxiv.org/html/2612.17172#S4.SS1) 的接口思路，试行时缩短推理预算。

### 实际运动前先检查工具

Fast-RUA 的第一次 CPU 回复有两次 `dry_run=True`，另有多余的 XML 结束标记。只检查了两次逆解，所需步数为 55 和 33。重试时按实际请求执行。没有实际驱动双臂的回复不计成绩。JSON 之外的代码不执行，只恢复内容完整、结尾只含重复标签的单个指令对象。

[坐标读数](baselines183/landmarks.py) 将头相机测量的物品和抽屉位置换算成机械臂能使用的参照点。所有位置一起列出，包含收拢和拉开的把手、物品、接近和越沿位置。Fast-RUA 得到绝对坐标。PEAR 读到的是从当前实际姿态到各处的增量。右手竖夹把手时俯仰接近 90°，此时欧拉角不唯一。计算差量时用实际偏航角表示同一旋转。

在 0 和 340 两个魔方初景用 [固定顺序](baselines183/check_landmarks.py) 检查几何与控制接口。两种工具分别测试在柜沿上方松手和下降后松手，8/8 通过并保持稳定。landmarks 给当前现场的坐标表，example 另向模型展示 [340 号的一个控制示例](baselines183/incontext.py)，只用在其他初景。示范、静态标定和网络生成分开计数。

### Fast-RUA 为什么第一次通过了判分却没放稳

[CPU 首图试跑](baselines183/previews.json) 让已发布的 Fast-RUA 看 0 号复位时的三张真实图片、关节换算的状态和相机标定读数。它生成了一个完整程序。第 316 步刚好进入成功范围，放手后抽屉回缩，魔方弹到了目标后方。独立复算了 316 步命令，动作再执行一次，整段记录的最大偏差为零。初次提示没有提到抽屉无锁，后续 fixtures、landmarks、example 都明确告知柜体特点，并建议右手保持夹住把手。

[单因素对照](baselines183/latch_control.py) · [原始工具调用和物理结果](baselines183/latch.json)。用相同的数值动作，只改变右手拉开之后的处理。后三行是人为对照，不能计作模型成功。

|处理|控制步数|静置后抽屉拉出距离|物品相对落区的前后偏差|静置后通过|
|---|---:|---:|---:|---|
|模型原动作，松手退臂|316|121.82 mm|+129.71 mm|否|
|松手但不退臂|278|121.36 mm|+133.16 mm|否|
|保持夹住|258|158.19 mm|−9.92 mm|是|
|保持夹住且补回 57 步等候|315|158.19 mm|−9.10 mm|是|

本例主要区别在于放置期间是否把抽屉稳定在打开的位置。正式试跑重新调用模型，控制器不会替它删除松手、退臂等动作。

### Fast-RUA 实时复验

固定 0 号题库原句、同一权重、初始画面、同样的几何读数和控制器。模型开局读一次三相机和状态，生成一段工具调用，执行器负责逆解。其余每个控制步的三机位均为实况录像。没有给模型后续物理状态或成功判断来替它选择动作。

|输入条件|手部动作|官方通过|静置后水平偏差|完整三机位|生成耗时|
|---|---|---:|---|---:|---:|
|相机与现场几何，无程序示范|右手持柜，左手在柜沿上方松开|258 步|−0.90、−9.92 mm|259 帧|61.70 秒|
|额外附 340 号的一个成功程序|右手持柜，左手先下探 26 mm|265 步|−1.35、−10.41 mm|266 帧|59.78 秒|

两次均通过静置检查。第一种 11 个调用含一次读状态和 10 次运动调用，第二种 11 次均为运动。无示范使用了工作台尺寸、相机定位、夹持轴、接近净空与保持抽屉的说明。模型自行挑选位置及顺序，不是裸图输入。第二次把 340 号的抓取水平坐标从 (−198, −147) mm 改成 0 号的 (−247, −127) mm。[模型调用](baselines183/fast_results.json) · [CPU 探索](baselines183/previews.json)

三种验证分开保存。首次静置失败后，原动作反事实试验识别出柜体回缩。另一轮仅告知无锁定，模型在尚未接触物体时就闭爪，360 步未成功。最后在相机读数中区分接触点与空中接近点，并用两种输入重新测试。没有删除模型输出的任何有效动作，最终 523 步均可用网络的工具答复、复位状态和机器人几何重新计算。

```bash
"$SIM" -Bu "$TOOLS/agent.py" "${common[@]}" --root "$OUT/f0" --model fast --modes landmarks --turns 3 --record
"$SIM" -Bu "$TOOLS/agent.py" "${common[@]}" --root "$OUT/f1" --model fast --modes example --turns 3 --record
```

使用末尾复跑入口的 common 环境。example 先准备 340 号示范。试验用的是通用 Transformers 实现和未融合的算子，耗时仅描述本次接入。

### PEAR 如何对接 RT2

PEAR 给的是相对当前读数的增量，长度为厘米、角度为弧度。把此前的位姿加到后一次输出上会积累误差。每轮从关节重新算手指位置和实际开度，头部相机标定得到初始接触点。模型每轮只能发一条四部分指令，左右手臂和两个夹爪都要写出。没有用仿真判分选择下一条指令。

首图 CPU 试跑中，模型直接让右手向前 20.2 厘米，斜着撞到柜面，到闭爪时 TCP 高 962.6 毫米。补充把手只能从正面进入后，模型先向前 14.2 厘米到达柜前，再向前 5.9 厘米接触。右臂第一次运动后，使用对应的固定后续控制分别做物理检查，前者拉柜 0 毫米，后者 157.25 毫米，后者静置成功。[首动作对照](baselines183/pear_entry.json) · [诊断代码](baselines183/prefixcheck.py)

另让模型自己完成前四次决策，113 个控制步，抽屉拉出 157.30 毫米。这是局部调试。首轮还在高出物品 10 厘米时就闭合了左爪。实况版明确区分空中净空与桌面接触，列出右手应持住无锁抽屉、左手应垂直下探和提起。每次同时提供所有参照点的距离。两个分支使用相同的几何提示，另一个分支还可看 340 号异景示范。

### PEAR 实时闭环

0 号魔方，两组都由同一个公开权重每轮读三相机和当前状态，实况推理使用贪心解码，保留首轮和最近七轮上下文。两组的唯一输入条件差别是有没有另一初景的示例。输入保留了相机测量与已知工作区几何。均未训练。

|设置|实际决策|步数|静置后抽屉拉开|结果|
|---|---:|---:|---:|---|
|仅标定和操作提示|14|282|0.00 mm|未打开|
|再加 340 号示范|11|266|157.89 mm|官方和静置均通过|

成功时右手从柜前空位向前 5.9 厘米，再单独闭爪。它根据 0 号的观测调整了示范参数，例如左手抵达抓取点上方的水平增量从 (2.4, −10.3) cm 改为 (4.4, −5.3) cm。第 101 步抽屉拉出超过 10 厘米，192 步物品抬高超过 5 厘米，235 步对准落区。静置后物体水平偏差 −0.88、−9.30 毫米。复算两条轨迹共 548 步，逐步命令以及每轮图像皆与原记录一致。[实际回复和参数](baselines183/pear_results.json)

无示范组的第二次回复同时要求前移 5.9 厘米和闭爪，夹指在碰到把手之前就完全闭合。[时序诊断](baselines183/pear_closure.py) 先按记录重放，282 步控制及状态全部复现。再只把这条指令分解为先到达、后闭爪，后面的增量维持原值。抽屉拉出 156.32 毫米，285 步成功，静置稳定。[物理对照](baselines183/pear_closure.json) 说明接触时机能决定这一例的成败。改写后的回放不计模型成绩。

```bash
"$SIM" -Bu "$TOOLS/agent.py" "${common[@]}" --root "$OUT/p0" --model pear --modes landmarks --turns 16 --record
"$SIM" -Bu "$TOOLS/agent.py" "${common[@]}" --root "$OUT/p1" --model pear --modes example   --turns 16 --record
```

先按下方入口构建 340 号示例。复现时保持上述两个独立输出目录和同一初景。

## 复跑入口

[三套环境和权重分片清单](baselines183/environments.json) 记录用到的包版本、模型提交与每个权重分片的字节数和公开 SHA-256，以及任务判分和提示文件的内容摘要。仿真环境单独保留。X-VLA 使用 Transformers 4.49.0，另三个模型使用 5.14.1，两个模型进程均不会覆盖仿真器的 4.57.6。

使用原实验的 [RT2 重置](worker181.py)、[关节几何](variant182.py) 和 [无渲染调试环境](world182.py)。在本仓库的 `exports/visual-steering-1202` 下用 `ops/size_runtime.py` 产生单卡环境，沿用原 GPU 和 Vulkan 绑定，包含 `ops`、`inference`、GAR 文档目录及本目录的 `baselines183`。RT2_BANK 指向冻结清单，SOLVER_CACHE_VERIFIED 指向项目的 solver 校验记录。所有输出使用新目录。

- SIM 为仿真解释器，TOOLS 为 baselines183。SRC 子目录 xvla、ora、fast、pear 取上表仓库的固定提交。PREFIX/models 下按相同名称放已校验的发布包。WORK 为现场数据目录，含相机标定 workcell.npz。配置见 [calibration.py](baselines183/calibration.py)。
- XENV 用 Python 3.10、PyTorch 2.7.1，PREFIX/xt 为依赖覆盖路径。QENV 用 Python 3.11、PyTorch 2.11、Transformers 5.14.1、tokenizers 0.22.2。PREFIX/qfix 与 PREFIX/q5 仅供该模型进程的库搜索。原仿真环境不装模型依赖。
- 每条命令分别运行。GPU 端与 CPU 调试分开。实时取图用 `--live`，每步留图额外用 `--record`。PEAR/Fast-RUA 的 raw 只给图像、状态和动作接口，calibrated 增加头相机测量值。两者都与各自原项目整套服务有差别。

```bash
"$SIM" -Bu "$TOOLS/xrun.py" --root "$OUT/x" --weights "$PREFIX/models/xvla" \
  --source "$SRC/xvla" --overlay "$PREFIX/xt" --python "$XENV" --instruction bank 0
common=(--data "$WORK" --prefix "$PREFIX" --source "$SRC" --python "$QENV" --live --seeds 0)
"$SIM" -Bu "$TOOLS/oralive.py" "${common[@]}" --root "$OUT/o" --model ora --modes offset --turns 80
"$SIM" -Bu "$TOOLS/agent.py" "${common[@]}" --root "$OUT/p" --model pear --modes raw calibrated
"$SIM" -Bu "$TOOLS/agent.py" "${common[@]}" --root "$OUT/f" --model fast --modes raw calibrated
"$QENV" -Bu "$TOOLS/evidence.py" "$RT2_BANK" "$CASE_DIR"

# CPU 物理检查。WORK/inputs 需先按 rtcase.py 生成 0 和 340 的首图。
sim=(--data "$WORK" --prefix "$PREFIX" --source "$SRC" --python "$QENV")
for kind in fast pear
do
  "$SIM" -Bu "$TOOLS/check_landmarks.py" "${sim[@]}" --model "$kind" --root "$WORK/map1$kind" --seeds 0 340 --modes full above
done
"$SIM" -Bu "$TOOLS/latch_control.py" "${sim[@]}" --model fast --root "$OUT/latch" --modes original release retain hold_time --test "$TOOLS/latch.json"
```

[逐例重算](baselines183/evidence.py) 只读原记录。检查初景、动作数、最终及静置后物品与抽屉水平偏差、物品抬升、对应夹爪开度，并核对控制器输出。X-VLA 从网络的 20 维输出独立恢复双臂命令。其余三款同时保存关节轴几何、实际夹指反馈或动作符号，以便从解码结果重新算关节命令。[小型录像](baselines183/film183.py) 按头、左腕、右腕拼接真实帧，连续录像与仅观测时刻的回顾分别标记。PEAR 的开度反馈使用两根夹指的实际关节位置，官方判分仍按环境的开度定义。
