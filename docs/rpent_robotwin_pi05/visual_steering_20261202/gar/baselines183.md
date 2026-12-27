# 183 · 四个模型如何跑同一个 RoboTwin 抽屉现场

[五题实验](plan182.md) · [192 局题库](protocol181.md) · [下轮设计](later182.md)

## 试验边界

从冻结的 put_object_cabinet 中找各模型一个完整成功例。沿用 clean 配置、场景和判分，优先选 0 号魔方。物品必须进已打开的抽屉并充分松手。记录首次官方成功、当步结果、再静置 200 个物理小步后的结果。所选现场可能兼作适配示范，逐例标注。这里不估计 192 局成功率。

- 复位核对 [rtcase.py](baselines183/rtcase.py)。192 个种子和逐景信息的摘要为 `04b6953956d718cbc7c6c6b147bfa02be246da4bc11c9083ea374fa03f6fad8f`。保留每次真实输入、响应、动作、终态和物理判分，单列官方提示和题库原句。
- 同一任务有重复文字。题库中 training_episode 指向文字来源，动作要按 seed 反查 training.json。0 号文字来自第 36 条，动作来自第 0 条。检查过 0、8、46、53、61、340 六个现场的专家回放，六个均成功且静置稳定。
- 大权重和原始帧保留在实验服务器。Git 只保存接入代码、版本、逐例轻量证据和说明。主训练只在已保存完整断点的换段时间借卡做限时测试。若需要拟合，安排在联合终评后、单任务前。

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
