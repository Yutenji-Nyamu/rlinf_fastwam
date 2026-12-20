# 训练加速索引

[GAR 满库落到一块快盘，恢复路径及校验](gar/60_snapshot.md)

[GAR 共享缓存上线后，按相邻训练步核算收益](gar/59_shared_live.md)

[共享图文特征上线及计算对照](gar/57_shared.md) · [评测复用三项物理优化的双卡交叉实测](gar/58_eval.md)

[图像和图文缓存的跨作业复用](gar/55_reuse.md) · [13.5k 存档期间的进程利用率及步速变化](gar/56_device.md)

[GAR 自主段 · 同配置的夜间与上午对照、正式缓存命中和双卡能耗](gar/54_speed.md) · [抽屉五提示复现实配](drawer192/04_train.md)

[GAR 自主长训 · 保存、恢复和缓存重建](gar/53_resume.md)

[双卡引导段实测 · 缓存命中、两卡错开缺帧、主存并行拼批和连续两次存档](238_SPEED126.md)

- [GAR 双卡 · 12 层与更大批量，主存复用，右手重开交接及采用结果](237_SPEED125.md) · [正式配置与存档格式](gar/52_runtime.md)

- [三组训练主存对照、两段 GAR 显存和 8 项进度](235_SPEED124.md) · [AE 存档及无损加载](236_GAR_AE124.md)

- [右手重开与两段 GAR · 反向重算、双卡梯度对照、单份存档](234_SPEED123.md)

- [抽屉双槽 · 注意力前向融合与保留 12 份前馈输出，含主存和重建对照](138_REGRASP_B32.md)

- [抽屉重抓 · 六项已启用加速、实际取数成本、GPU 时间线与可释放的注意力副本](137_CABINET_REGRASP_TIMING.md)

- [抽屉三种输入长度逐档对照与占位提示](133_CABINET_PREVIEW_SPEED.md) · [历史优化迁移范围](115_SLOT2_ACCELERATION_AUDIT.md)

- [抽屉逐项双卡计时、等值检查与采用结果](129_CABINET_SPEED.md)

- [抽屉任务 · 独立预热两种视图、复用各槽位的配置、逐项验收](127_CABINET_CHECKS.md)

- [三槽共用训练入口、双版本视觉缓存与 2,554 个位置的双卡实测](124_SLOT3_SPEED.md)

- [30k 终点的归一化、同时输出两种精度和主存预取对照](121_SLOT2_END_TO_END.md)

- [大块槽 2 的快盘恢复、选择性卸载、整步对照与算子排序](120_SLOT2_RAM_EXPERIMENT.md)

- [五项整步对照、前向门控及逐模块时间](119_SLOT2_FORWARD_AND_BACKWARD_TESTS.md)

- [四万步槽 2 的正式 GPU 时间线与后续优化顺序](118_SLOT2_FUSED_HOTSPOTS.md)

- [槽 2 在 24,500 步的整步试验、GPU 时间线与主存对照](116_SLOT2_WHOLE_STEP_TRIALS.md)

- [双槽生产实配、历史逐项试验、成本排序与下一批候选](115_SLOT2_ACCELERATION_AUDIT.md)

- [槽 2 的 loss、快盘与耗时，父配置恢复实测和 OOM 取舍依据](114_SLOT2_TRAINING_PROFILE.md)

- [256 行排序训练的主存、投影与实际反向算子](110_SORTING_TRAINING_MEMORY.md) · [两种门控反向融合的完整更新对照](112_SORTING_GATE_BACKWARD.md)

| 训练的哪一步 | 目前的证据与取舍 | 记录 |
|---|---|---|
| 反向算提示梯度 | 256 行每步反向约 590–593 ms。18 个联合层的一部分会重做已丢弃的前向。排序 Muon 保存八层前馈投影，跳过最终不会参与 loss 的图文输出，整步快 5.29%。两步固定输入的 loss、786,432 个梯度和更新值一致。柜子 256 AdamW 的启动器用本任务实际批次比较原版和同一组合，数值一致、两次前后交换的测试都有收益、显存有余量才选用。柜子用自己的图像缓存。 | [现用 256 行实测](101_PROMPT256_MUON_STEP_COST.md) · [测试实现](../../../exports/visual-steering-1202/training/size_prompt_step_trial.py) |
| 前向图文前馈 | 总前向约 342 ms，图文前馈线性投影约 89 ms。先区分大型矩阵乘本身与结果写回，定位哪些算子等待带宽。若同一中间张量接连被读写，可局部融合激活和乘法。保留 BF16 原运算顺序，再测整步的额外收益。 | [前向与反向细分](105_EVALUATION_AND_TRAINING_TIMING.md) · [NVIDIA 性能分析](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts) · [PyTorch 局部编译](https://docs.pytorch.org/tutorials/recipes/regional_compilation.html) |
| 反向的求导与复制 | 32 行实测逐元素和复制合计 211 ms，密集矩阵乘 178 ms。矩阵乘中约 121 ms 用于求导，57 ms 用于重做前向。256 行真实更新的逐元素约 191 ms、复制与转换约 87 ms。注意力分数矩阵仅两个方向的精度转换即约 34 ms，门控求导乘法约 29 ms；进一步取舍见页首双卡对照。 | [归属与时间](105_EVALUATION_AND_TRAINING_TIMING.md) · [选择性重算](https://pytorch.org/blog/activation-checkpointing-techniques/) |
| 模型读相机图 | 尺寸排序反复使用 50 条示教。视觉塔冻结、无随机图像增强时，共享三相机特征可省重复编码。柜子 13,460 帧运行内按自身帧号建缓存，两个任务分开。 | [缓存适用条件与同输入测试](94_ACCELERATION_SCOPE_AND_MEASUREMENTS.md) |
| 两卡汇集、更新和存档 | 通信只计未被计算覆盖的等待。256 行优化器本身约 2–3 ms。历史 DSRL 的融合优化器和并行 Q 网络解决了另一种更新瓶颈；在当前提示 SFT 上排在反向和前馈之后。 | [时间线与快盘策略](96_QUEUE_ETA_AND_TRAINING_PROFILE.md) · [DSRL 实测](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4fbe8b6fe697fed5b5d48030eef043de98041a3c/docs/dojo_rl/24_DSRL_FP32_ACCEL_20261105.md) |

完整训练的采用依据为固定批次、动作、噪声、权重与优化器后，两次更新的梯度和参数通过对照，同时记录墙钟、显存和建缓存的一次性成本。[早期 B32 测量](88_SORTING_OPTIMIZATION_EVIDENCE.md) · [跨作业缓存和条件](92_SORTING_ACCELERATION.md) · [评测加速索引](108_EVALUATION_SPEED_INDEX.md)
