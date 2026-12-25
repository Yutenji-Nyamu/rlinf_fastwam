# 175 · 先量一次推理，再选 FP8

**12 月 25 日更新。** 本页保留为后续储备。此次[百步主线](180_window173.md)沿用现有精度和加速，不增加 FP8、量化或编译改动。

[当前结果](172_status172.md) · [长窗口](173_window172.md) · [评测优化记录](152_eval163.md) · [多任务和视觉监督](171_supervision171.md)

## 结论

这一轮的机器是 H100。先保留 BF16 作为基准。优先缩短收到画面到发出第一个动作的等待。同一画面反复改引导时，复用图文前缀。新画面多时优先测固定形状下的编译、融合和 CUDA Graph。图文矩阵乘法仍占大头时，优先测试只量化图文主干的 FP8 推理。训练和推理各做一张耗时表。

### FP8、INT8、INT4 怎么选

|手段|改动的位置|什么时候可能快|
|---|---|---|
|权重 INT4 / INT8，激活仍为 BF16|把部分线性层权重压小，推理时读出和解包|权重读取主导，且解包和反量化足够便宜|
|FP8 W8A8|线性层的权重、激活带缩放进入低精度矩阵乘法|矩阵够大且有硬件对应的高效内核|
|INT8 W8A8|用整数量化权重和激活，校准异常通道|部署引擎的整型内核优于浮点路径|
|FP8 混合精度训练|让部分矩阵乘法的前向和反向用低精度，高精度保留更新|可训练模块的矩阵乘法确实占用大量时间|
|量化感知训练|在训练时模拟部署量化误差再微调|部署量化已证实能提速，但精度掉得明显|

FP8 本身是一种低精度表示。BF16 存一个元素要两字节，FP8 要一字节。只有改用 FP8 存放的部分才有这份理论节省，还要考虑缩放因子、额外副本和算子转换。训练时的优化器、图像、仿真、通信以及主存里已保存的图文特征照原格式继续占用。常见的 E4M3 偏重精度，E5M2 能表示更大动态范围。[FP8 格式](https://arxiv.org/abs/2209.05433) · [NVIDIA Transformer Engine 配方](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html) · [SmoothQuant](https://arxiv.org/abs/2211.10456)

## 哪些速度有直接实测

|来源及条件|观测|如何用|
|---|---|---|
|[LoopQ，表中 H100 NVL 的 π₀.₅](https://arxiv.org/html/2611.05093)，批宽 1，同一 GGML 实现|F16 67 ms，AWQ W4 cuBLAS 75 ms，RTN Q4 MMQ 89 ms|低比特权重在这组基准里反而慢。与 FP8 分开判断|
|[VLA-Triage 跨 GPU 研究](https://arxiv.org/html/2611.06710)，H100，OpenVLA-OFT|相对同样编译的 BF16，静态 FP8 整网 1.43 倍，前缀计算 1.68 倍|相同后端、相同编译级别再比，分开报告整网和模块|
|[NVIDIA Jetson AI Lab](https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/)，Thor、π₀.₅ LIBERO、预测长度 10|PyTorch BF16 约 132 ms，TensorRT FP8 约 54 ms，再混 NVFP4 约 49 ms|2.4 倍包含换引擎的收益。GAR 需要在当前服务器单独分出引擎与精度两份收益|
|[DLSS 5 技术页](https://research.nvidia.com/labs/adlr/DLSS5/)|携带时间状态，使用运动信息，并围绕单帧预算设计推理|可以借鉴同帧重用及历史条件，公开资料没有给出适合 GAR 的精度选择实验|

如果模型只占一局用时的 25%，模型加速两倍，整局耗时只减少 12.5%。这是算例。正式表分别记首个动作 P50/P95、有效动作/秒、192 局墙钟和成功率。首动作与仿真吞吐分开看。

## 实现顺序

1. **基线。** 一步、CFG 1、4 行推理、正式 24 路评测以及当前的预演与显示复用都保留。取空中、接近、双臂、恢复的同一批记录。分别测单条、真实四行、16 行兜底，以及 CFG 双分支。拆预处理、图文、动作、通信与仿真。单机器人和全评测各记墙钟。
2. **先改执行。** 同相机图、同状态、同文字和同权重才考虑复用前缀。只换数值目标时重算动作头。调 CFG 切换文字时分别缓存两种前缀。比较原 BF16、编译后的 BF16、适合固定形状的图捕获。数值与闭环都保持时选择较快路径。
3. **推理先做训练后量化。** 在上述最快 BF16 基线上，以相同图像、状态和提示组成校准集，覆盖风格和罕见恢复。试图文大矩阵 FP8。先使用 [torchao](https://docs.pytorch.org/ao/stable/workflows/inference.html) 的可替换线性层或 [ModelOpt](https://nvidia.github.io/Model-Optimizer/guides/_pytorch_quantization.html) + [TensorRT 显式量化](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html)。保留动作专家、引导编码、输出投影及归一化的原精度。用同一后端的高精度版本作对照，复算近远目标响应、夹爪开合时刻和成功翻转。
4. **训练另测。** 本次 170 每卡 99,997/100,000 批命中前缀缓存，图文主干已冻结。将图文计算改为 FP8 主要影响建缓存和评测。想加快更新，先测动作专家的前馈大层，保留主权重、优化器、损失和关键归一化的原始精度。可选 [Transformer Engine 的 HYBRID](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html) 或 [torchao float8](https://docs.pytorch.org/ao/stable/workflows/training.html)，一次只测试一种。记录缩放状态的断点恢复，比较梯度、参数变化、每秒有效监督动作和显存峰值。
5. **低精度缓存独立处理。** 是否把现有的 BF16 前缀缓存改成 FP8 会影响每一步后缀读到的键值。只在主存带宽或容量成为瓶颈时测。先检查是否能更少分段、是否改变抽样，再谈整轮收益。

目前没有切换正式精度。100 步方案先完成 BF16 的正确性和速度基准，避免把窗口、起始权重和精度同时改变。
