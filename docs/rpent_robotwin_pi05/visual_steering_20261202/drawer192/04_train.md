# 训练 · 从指定父权重复原每一段

[里程碑](README.md) · [三池数据与初始化关系](03_data.md) · [配置生成器](run128.py) · [权重摘要](training.json)

## 复训的最短路径

要复训 27k 重开提示，从包内的 `task/size_prompt.pt` 开始。原始 π0.5 和槽 1 都冻结，槽 2 先复制任务提示，再单独更新。它与防推、放置、重抓分别训练，评测时才由路由组合。复训重开无需先跑另外三条恢复训练。

|目标|使用实配|产物|
|---|---|---|
|普通任务|[task](train/task.yaml)|50k，供所有恢复训练加载|
|重抓|[regrasp](train/regrasp.yaml) → [retry75](train/retry75.yaml)|父 46.5k → 新 40k|
|放置纠偏|[recenter](train/recenter.yaml) → [placement75](train/placement75.yaml)|父 44.5k → 新 36k|
|防推|[prevent75](train/prevent75.yaml) → [prevent113](train/prevent113.yaml)|父 34.5k → 新 22.5k|
|右手重开|[reopen113](train/reopen113.yaml)|从任务提示初始化，训至 30k，选 27k|

使用已发布的父权重可以单独复训每个节点。若从头训练整棵树，将每个子节点的 `frozen_prompt` 指向本次槽 1，旧版续训的 `size_initial_guide_from_task` 指向本次父提示的对应步数，保持数据和调度不变。跨阶段只继承提示，优化器重置。

## 生成配置

沿用[推理准备](01_reproduce.md)定义的路径，在 SFT 环境执行。`INPUTS` 指向[还原的八份清单](03_data.md)的上一级目录。所有配置从正式运行的 `resolved.yaml` 提取，脚本恢复本地路径，同时清空原作业的中途续跑位置。

```bash
export PYTHONPATH="$WORK/training:$WORK/rlinf"
export RLINF_CODE_WORKING_DIR="$WORK/rlinf" RLINF_PATH_ENV_MERGE_MODE=override
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
"$PY" -B "$DOC/run128.py" configs --work "$WORK" --package "$PKG" \
  --base "$NATIVE" --inputs "$INPUTS" --out "$RUN/configs"
```

[抽样器](../../../../exports/visual-steering-1202/training/size_pools.py)的 `DATA/source_manifest.json` 中，`sources` 下名称 `put_object_cabinet` 对应的 `canonical_root` 需与 `windows.json` 内 `raw[0].root` 一致。新机器把 `DATA` 指向独立清单目录，并按本机资源映射 Ray 节点和卡号。先按[原预计算入口](../../../../exports/visual-steering-1202/ops/cabinet_stages.py)的 `precompute(1,cfg)` 用 task 配置构建 13,460 帧原图特征，确认两卡指向同一缓存。恢复段继续使用它。留出共享内存空间。

原部署使用[训练驱动](../../../../exports/visual-steering-1202/training/acceptance_driver.py)管理启动、退出和续跑。独立环境准备完毕后，其调用的 [Hydra 训练入口](../../../../exports/visual-steering-1202/training/size_entry.py) 等价命令如下，以重开为例。

```bash
"$PY" -uB "$WORK/training/size_entry.py" \
  --config-path "$RUN/configs/reopen113" --config-name size_ranking
```

输出根目录取 `runner.logger.log_path`，在 `slot2-reopen113-256-adamw/checkpoints/global_step_27000` 取 `size_prompt.pt` 和 `size_policy.json`。绑定脚本默认核对发布权重哈希。新训练产物单独记录摘要并在新实验目录评测。

## 训练与加速实配

- [提示实现](../../../../exports/visual-steering-1202/training/size_prompts.py)。每份提示 256 行，每行图文侧 2,048 维、动作侧 1,024 维，合计 786,432 个可训练参数。使用 π0.5 原三视角和状态，不加图像增强，不更新基座、不用 LoRA。
- [训练更新](../../../../exports/visual-steering-1202/training/size_worker.py)。两卡 FSDP，单卡 16，总批量 32，seed 1000，4 个供数进程。AdamW，学习率 0.01 余弦降至 0.001，无预热，β 为 0.9 / 0.999，ε 为 1e-8，权重衰减 0，梯度裁剪 1。每个阶段的训练终点和学习率衰减终点见[清单表](03_data.md)。任务每 100 步、恢复每 500 步保存。
- **少做重复计算。** [共享视觉特征](../../../../exports/visual-steering-1202/training/size_shared_vision.py)，缓存限额 144 GiB。缓存冻结的图像编码，提示影响的后续图文计算仍运行。训练保留层号 2、5、8、11、14、17 的中间结果，减少反向重算。
- **两套注意力路径。** 任务配置启用 `size_action_loss_only` 并保留 8 份前馈输出。双槽阶段关闭此开关，走 `fuse-score+cast+norm+ordered+fork+dual/fwd,gpu12`，在专用路径保留 12 份前馈输出。两者都使用 FP32 主权重、BF16 计算参数、FP32 归约。这里不使用 GAR 的冻结图文缓存或动作专家存档。
- **实际核验。** `configs` 生成的八份配置与现场存档逐项比较，通过路径重映射、父提示逐字节核对和 `resume_dir=null` 的新训练设置验证。启动命令给出原入口调用关系，本次没有新起训练进程。
