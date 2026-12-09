# 尺寸排序的快盘存档与评测记录

## 实验工作目录

训练基座和官方 50 条示教均位于 `/data`。三相机特征在共享主存中。训练作业、事件、恢复状态及新检查点写入 `/data/chenyiteng/models/size-ranking-1207/working`。已有调度、评测及图表通过原作业路径访问。切换发生在已提交的断点之后，目录原子交换。[工作目录与保留逻辑](../../../exports/visual-steering-1202/training/size_fast_storage.py)

| 作业 | 训练直接写入 | 后台保留 |
|---|---|---|
| 动作专家 | 每 500 步提交可恢复的完整断点，约 51.47 GiB | 快盘保留最新及最近 500 步平均训练 loss 最低的断点。相同时两者共用一份。新策略的慢盘归档数为零 |
| 软提示 | 每 100 步保存提示表、两卡优化器及随机状态 | 最新及最低 loss 留在快盘，每 1,000 步完整小档从后台复制到 Data2。当前所有目标终点均为千步整数 |
| 历史数据 | 保留已有原始路径及发布过的引用 | 旧策略每千步存完整恢复档，中间的 500 步另存推理权重 |

两份动作专家共约 103 GiB。发布下一份时旧的最近档和最佳档还能恢复，三个不同代次同时存在时约需 154.4 GiB。48 GiB 是写完后希望留出的余量，快盘剩余不足预期时输出提示，训练作业始终写快盘。后台按已完成标识和连续的 loss 窗口更新指针，期间中断的新档不参与选择。[存档回归用例](../../../exports/visual-steering-1202/ops/check_size_fast_storage.py)

43,000 步选盘时快盘剩 35.7 GiB。原生保存把 15.4 GiB 完整权重及两卡共约 36.0 GiB 的恢复状态写到共享机械盘。保存历时 3,326.6 秒，有效吞吐约 16.6 MB/s。当时采到内核写回限流，整机约 317 GiB 脏页，另有归档 I/O。未将整机脏页归属于单一训练进程。快盘 43,500 步写完用时 67.8 秒。[前一批磁盘实测](../../../exports/visual-steering-1202/public/size-disk-headroom-dec09.json)

## 同一初景下验证快速评测

正式评测每 50 个动作保存一次策略实际收到的头图、双腕图、状态、指令、噪声种子与动作块。模拟器按原频率执行每个动作并保存轨迹几何与状态，遇到官方终局立即结束。完整逐动作三相机 PNG 另由采集入口的显式参数 `--collect-action-images` 开启。[评测入口](../../../exports/visual-steering-1202/inference/size_eval_episode.py)

以下两条历史裸跑分别在同一初景重置两次，回放相同的实际动作。逐动作采三相机与快速记录之间，策略调用处的三相机像素、状态、动作、指令、噪声编号及全部物理步骤的轨迹数组均逐值相同。每卡 48 环境的正式吞吐单独按 96 局统计，表内是独立单场回放耗时，未含模型推理。[配对程序](../../../exports/visual-steering-1202/ops/check_size_recording_parity.py)

| 种子 | 原生终局 | 动作 / 策略调用 | 逐动作 PNG | 快速记录 |
|---|---|---:|---:|---:|
| 384094 | 成功 | 278 / 6 | 98.21 s | 12.24 s |
| 384005 | 动作上限，失败 | 1,200 / 24 | 412.98 s | 41.25 s |

正式路径继续采用每卡一份常驻模型、4 个模拟器进程、就绪观测合批，按需初始化 cuRobo。保留三路策略相机、10 次去噪、50 动作以及原生成功判定。Dojo 的历史 100 动作试验虽从 214 秒变为 142 秒，两次初始像素已有差异；本次结论来自 RoboTwin 同现场逐值对照。[Dojo 并发复盘](../../dojo_u_video/13_PARALLEL_AUDIT_20261025.md) · [历史 96 局及新版排期](91_SORTING_QUEUE_FORECAST.md)

## 训练计算与下一项优化

视觉缓存只对冻结视觉塔与确定的像素预处理启用。23,170 帧 × 3 相机的 BF16 特征占 67.9 GiB 主存，建一次 4 分 55 秒；动作专家与 32 行提示分别实测吞吐增加 16.8% 和 16.7%。缓存之后的任务提示、语言和动作噪声照常训练。用相同的样本、噪声、时刻和权重比较连续两次优化器更新，全部可训练梯度与更新后的参数逐值相等。[缓存键、实测及准确性](92_SORTING_ACCELERATION.md#一台机器只算一次冻结视觉特征)

位置表按本批 token 位置计算，18 个联合层及其反向重算可以共用它。每层仍以各自的查询、键执行原旋转。对照使用双 H100、总 B32、同一共享视觉库、相同保留层和同一真实断点。两次完整更新比较 loss、所有可训练参数梯度及更新值；预热后各计 20 步，并在计时外分解前向、反向和优化器。[整步对照](../../../exports/visual-steering-1202/training/size_rope_trial.py) · [Transformers Gemma 的位置表实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma/modeling_gemma.py)

动作专家 47,500 步断点有 693,422,112 个可训练元素。用相同数据、噪声、优化器和学习率，复用角度表与原生实现的两次 loss、梯度、更新后参数均逐值相同。原生 46.025 窗口/秒，复用 46.027；两段各十步的速度差方向不同，动作专家继续用原生。完整原生更新中位数为 694 ms，采样的分段计时为反向 430 ms、前向 243 ms、优化器 20 ms。采样在计时之外，三段中位数之和可与整步略有差别。冻结图文塔的两类 MLP 矩阵乘每卡合计约 188–193 ms，是此次剖析最重的两种形状。[逐项实测](../../../exports/visual-steering-1202/public/size-fast-work-eval-dec09.json)

动作专家可先拆出冻结图文前缀。后续软提示训练优先裁全空文字列，其次考虑联合层内存复制与门控运算。单卡原生剖析中，大形状逐元素门乘占 31.6 ms、GELU 占 10.5 ms，图文宽度的一类 `copy_` 占 26.7 ms。这些包含同形状的多次调用，可用来选择对照对象；精确节省量要由完整更新检验。Gemma 的 GeGLU 有公开融合实现，可先只编译门控小块，观察张量读写与 BF16 梯度。[Gemma GeGLU 实现](https://linkedin.github.io/Liger-Kernel/High-Level-APIs/) · [PyTorch 局部编译](https://docs.pytorch.org/tutorials/recipes/regional_compilation.html)

下列位置按实际测量拆解。每种候选改动都可用相同数据和噪声验证完整更新。

| 可优化的位置 | 本项目的具体线索和取舍 |
|---|---|
| 批内共同的空文字列 | 在真实的两个 B32 批次、合计四个每卡 B16 输入中，文字固定补到 200 位，其中每卡每批有 111–115 列对全部样本都无效。按本例最少的 111 列算，动作专家总序列可从 1,018 缩到 907，单层注意力分数格数约少 20.6%。可保留全部有效 token 的原 position ID、掩码与 50 个动作位置，只裁本批共同空列。GPU 的舍入和整步收益需独立测定。[Transformers 批内填充](https://huggingface.co/docs/transformers/pad_truncation) · [PyTorch 的 padding 与注意力](https://docs.pytorch.org/tutorials/intermediate/transformer_building_blocks.html) |
| 主存特征到 GPU | 当前每卡每批 16 帧，三相机 BF16 特征合计 48 MiB。从主存分别取出三路，再同步搬到设备。可用两组小型页锁定缓冲，在 GPU 算当前批时准备下一批；按原采样次序传递，整座 68 GiB 特征库继续用普通主存。[PyTorch 实测与传输条件](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html) |
| 联合层内存复制 | 两个塔每层都在第一条残差后执行一次 `clone()`。18 层合计 36 次前向复制，反向重算另计。已核实部署版门控残差用加法返回新张量，RMSNorm 的前向返回重新计算的张量。可先去掉该处复制，核对同批梯度、参数更新与峰值显存。Q/K/V 投影与门控 MLP 的逐元素操作可各自局部融合，收益按整步复测。[PyTorch 算子融合](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html) |
| 冻结图文塔的 MLP 与 K/V | 47.5k 实测最重的两种矩阵形状是 15,488×2,048 乘 2,048×16,384，以及从 16,384 投回 2,048。15,488 对应每卡 16 个窗口 × 968 个前缀位置，定位到图文塔门控 MLP。首选先把冻结前缀前向独立出来，每步仅在 GPU 算一次，18 层 K/V 供动作端读，约 272 MiB/卡。这样可先省联合反向的前缀重算。验证后再考虑跨步主存缓存，后者约 385 GiB、每输入窗口约 17 MiB。训练图文提示时，梯度需要穿过前缀，这项只用于动作专家。[OpenPI 前缀与去噪路径](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/pi0_pytorch.py) · [PyTorch 梯度模式](https://docs.pytorch.org/docs/stable/notes/autograd.html) |
| 双卡取回分片权重 | 旧 32 行时间线的两卡各有 19 / 46 ms 的取权重未被其他计算覆盖。若新时间线上仍有等待，再试提前一层取权重；显存会同时容纳两层的权重。[PyTorch FSDP 预取](https://docs.pytorch.org/tutorials/intermediate/FSDP_advanced_tutorial.html) |
| 融合注意力与数据预取 | 已测 cuDNN 注意力在有效 token 上的输出相对 L2 差 18.81%，正式训练继续用原生注意力。历史提示训练仅约 3% 主线程采样在等数据，优先于原图解码的是上面的矩阵运算和内存传输。[单层数值核验](92_SORTING_ACCELERATION.md#用真实训练输入核对计算变化) · [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) |
