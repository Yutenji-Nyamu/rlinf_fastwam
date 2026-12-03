# Sidney π0.5 两卡 SFT 接入

状态：深圳1机两卡验收通过。两步loss为0.0234/0.0259，grad norm为0.764/0.808，四组参数probe均有非零更新；CP2包含full_weights与两个rank训练分片，namespace清理完成。实际get_model在CPU重载后，813个Tensor的dtype、shape和值全部精确相等：[回执](../public/checkpoint-reload.json)。正式视觉＋语言SFT尚未开始；队列已取消语言单独分支，顺序为GRPO至300 → visual 50k → 原EXPO/RLT。参数含义与多任务扩展见[09](../../../docs/rpent_robotwin_pi05/visual_steering_20261202/09_TRAINING_AND_MULTITASK.md)，microbatch实测见[MICROBATCH_BENCHMARK](MICROBATCH_BENCHMARK.md)。

## 复用链

`examples/sft/train_vla_sft.py → FSDPVlaSftWorker → official OpenPI loader → OpenPi0ForRLActionPrediction.sft_forward → 原 flow-matching MSE`。

正式仅 `sidney_visual`：读全部50任务的joint数据，头图使用统一GR00T2抓取圆点/释放十字、不加线，文字为 `Task goal: 原目标\nCurrent instruction: 当前具体子指令`；双腕、状态和原专家动作继续复用。一个模型同时学习新增语言和视觉条件。配置保留 `pi05_sidney_robotwin`、absolute QPOS14、H50、mean/std 和原模型 `norm_stats.json`；关闭专家单独训练及 LoRA。

优化主要来自 [Sidney 的 train_config.json](https://huggingface.co/SidneyXie/pi05_robotwin/raw/main/train_config.json)：原batch_size16，AdamW LR2.5e-5，β(.9,.95)，eps1e-8，WD.01，clip1，warmup1k，decay30k至2.5e-6，seed1000。先测global16下micro1/2/4/8，再测global16/32/64；用户已选**global32＝两卡×每卡micro16×累积1**，31.11窗口/秒。原两步验收保留global16/micro1/累积8。调度分支 `lerobot_cosine_decay_with_warmup` 按 [LeRobot原公式](https://github.com/huggingface/lerobot/blob/main/src/lerobot/optim/schedulers.py#L119)：预热倍率(step+1)/(1000+1)，随后cosine按绝对step/30000计算，30k后维持最终LR。正式保留50k更新和原日程，合计160万个采样窗口；2步验收只跑正式日程前两步，不缩改warmup或损失。

## 当前源码发现与最小处理

| 原行为 | 本目录处理 |
|---|---|
| OPENPI分支未接actor.seed/data.num_workers | 让已有loader两分支都接这两个字段 |
| 新repo_id会覆盖asset_id | 配置显式原norm_stats_path，复用已有路径处理 |
| get_model强制部分参数BF16，直接影响AdamW更新精度 | 仅本配置启用sft_fp32_master；FSDP计算BF16、参数/优化器FP32 |
| 前向创建FP32噪声/动作张量 | 本配置让FSDP子模块cast_forward_inputs，进入BF16 projection前转换 |
| FSDP action_out_proj 输出BF16，但原OpenPI MSE目标为FP32 | 仅本任务给投影输出加FP32 cast hook，原MSE两侧同为FP32；投影计算、主参数和训练循环保持既有精度配置 |
| 继承的OpenPI前向固定启用crop/rotate/color augmentation | 仅本配置关闭sft_image_augmentation，对齐Sidney原训练配方 |
| FSDP配置及SFT入口关闭gradient checkpointing；上游Gemma expert训练前向又启用自身检查点 | 沿用实际上游行为，FULL_SHARD与microbatch1已经完成两步验收 |
| 通用embodied eval未实现 | 此处不设val_data；后续由已有RoboTwin rollout评价 |
| get_model支持full_weights但默认需要stats | 重载继续指定原stats路径 |
| get_model原post-load BF16 cast会舍掉FP32 checkpoint的小步变化 | 只在本任务full_weights加载分支，load前升FP32、load后保留FP32；base初始化与普通推理维持原cast |
| 保存后的embed_tokens/lm_head为两个不同Tensor，构造器默认将它们绑定 | full_weights加载前仅解除这两个Parameter的alias，分别恢复原键；base safetensors路径保留 |

FP32保存参数与BF16计算的语义见 [PyTorch FSDP MixedPrecision](https://docs.pytorch.org/docs/2.15/fsdp.html#torch.distributed.fsdp.MixedPrecision)。短测可用 `verify_sft_update` 在实际optimizer初始化之后，对每次训练前后参数取样，记录各模块变化；正式配置不开此采样。

实际首个GPU训练前向已到达反向，发现原OpenPI的FP32目标与FSDP投影BF16输出直接进入MSE，导致 `Found dtype Float but expected BFloat16`。第7项补丁只在 `sft_fp32_master` 分支为 `action_out_proj` 注册输出FP32转换；转换可反传，不新增参数，不改state_dict键，重载时由同get_model入口重新注册。保持原FM MSE和整套优化预算。原RLinf validator禁止同时启用FSDP mixed_precision与amp_autocast，因此保留已有FSDP精度路线，在损失入口完成转换。PyTorch也将MSE列入[应以FP32执行的AMP算子](https://docs.pytorch.org/docs/2.15/amp.html#cuda-ops-that-can-autocast-to-float32)。

这个dtype边界的CPU复现入口为 `CUDA_VISIBLE_DEVICES='' PYTHONPATH="$RUNTIME" "$PY" "$TRAINING/verify_mse_dtype.py"`；完整模型两卡两更新、存盘与CPU精确重载均已通过。

checkpoint重载还区分原始base与训练产物：base safetensors仍走已验收的原初始化；仅当 `sft_fp32_master=true` 且路径含 `full_weights.pt` 时，先将构造出的参数存储升到FP32再加载，并跳过加载后的BF16量化。CP2实测保存的token embedding与lm_head分开且值不同，而HF构造器默认tie；因此full_weights加载前仅解除该alias，分别恢复两键。普通checkpoint推理继续采用原BF16计算配置。原runner随后加载rank训练分片的resume机制保持不变。`verify_sft.py --mode checkpoint`逐项检查实际get_model返回的state_dict与保存full_weights的dtype、shape及精确Tensor相等。

后续A4比较训练后的视觉＋语言模型时，使用本隔离RLinf的修复factory加载训练产物；原base推理入口和dtype合同保持。依据见[源码配方矩阵第10节](../../../docs/rpent_robotwin_pi05/visual_steering_20261202/08_RECIPE_SOURCE_MATRIX.md)。

## GPU与运行环境

已按现场 `formal.yaml` 的 `5,6` placement 设置；不是仅依赖driver的CUDA环境。`visual_sft` node group明确使用已有OpenPI环境和隔离runtime；JAX固定CPU，数据worker不建额外GPU上下文。配置只启动actor，不启动环境/渲染进程。

节点范围按实际 scheduler parser 使用字符串 `node_ranks: "0"`，包含 node group 与其 env_configs 两处；解析为节点 `[0]`，placement 为物理 `5,6`，已在[实际两步SFT](../public/sft-acceptance.json)中执行。

以下变量由父任务绑定已经创建的隔离源码及部署目录：

```bash
RUNTIME=/data/chenyiteng/deployment-20261202/visual-steering56/rlinf
TRAINING=/data/chenyiteng/deployment-20261202/visual-steering56/training
PY=/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python
export PYTHONPATH="$RUNTIME"
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 仅补任务隔离runtime中的明确源码位置。
"$PY" "$TRAINING/apply_runtime_patches.py" --runtime "$RUNTIME"

# 只读数据，使用与训练相同的loader/transform/stats。
CUDA_VISIBLE_DEVICES='' "$PY" "$TRAINING/verify_sft.py" \
  --config "$TRAINING/config/sidney_visual_acceptance.yaml" --mode data \
  --output "$TRAINING/data-smoke.json"

# 两个真实更新；完整保存发生在step2；用统一driver清理本namespace。
bash "$TRAINING/launch_sft.sh" sidney_visual_acceptance VisualSteeringSftAcceptance
```

真实训练日志应包含finite loss/grad_norm、非零 `update_probe_*_max`。随后检查 `global_step_2/actor/local_shard_checkpoint/checkpoint_rank_{0,1}.pt` 与 `actor/model_state_dict/full_weights.pt`，并运行：

```bash
CHECKPOINT=/data/chenyiteng/results/visual-steering-20261202/sidney_visual_acceptance/checkpoints/global_step_2
CUDA_VISIBLE_DEVICES='' "$PY" "$TRAINING/verify_sft.py" \
  --config "$TRAINING/config/sidney_visual_acceptance.yaml" \
  --mode checkpoint --checkpoint "$CHECKPOINT" --device cpu \
  --output "$TRAINING/checkpoint-reload.json"
```

这个CPU入口核对全量key/shape、各模块代表tensor与原始权重的差值，并用实际get_model重新加载后逐Tensor精确比对保存值。两步更新的直接证据来自训练前后probe；与原权重的差异包含初始化cast，单独记账。若后续有GPU slot，可另加 `--device cuda:0 --forward` 计算一次原SFT前向的finite loss。

历史验收配置读取 `a2b-smoke2-tcp/marked` 的两局示教；microbatch短测使用 `a2b-clean100/marked`。正式配置已改为 `/data2/chenyiteng/visual-steering-20261203/robotwin50/joint`；该根全部50×50局及语言标注齐备后生成 `BUILD_COMPLETE.json`，队列才启动正式SFT。

正式只执行一次，从Sidney原始模型开始，50k更新；已有完整checkpoint自动传给原runner.resume_dir。由父任务既有队列hook调用：

```bash
SFT_TIMEOUT_SECONDS=0 bash "$TRAINING/launch_sft.sh" sidney_visual VisualSteeringSftVisual
```

正式输出为 `/data2/chenyiteng/visual-steering-20261202/sidney_visual`。本次完整checkpoint合计82,869,289,080 bytes，约77.18GiB；正式训练的保存与轮换集中在余量约8.2T的本人Data2目录，`/data`继续放模型、数据与短测。acceptance配置显式覆盖回 `/data/chenyiteng/results/visual-steering-20261202`，本次已验收CP2路径保留；这一调整仅改变正式日志/检查点位置，训练配方与数据路径不变。

`checkpoint_state.py` 在原SFTRunner保存完成后写`sft-complete.json`；只有两个rank训练分片与full_weights均已落盘的点参与resume及旧点轮换。本训练保留最近完整点，终点包含最终full_weights。轮换记录在各自checkpoints/rotation.jsonl；局部中断目录保留。

## 共享 Ray 短测入口

在线slot调用 `bash "$TRAINING/launch_sft_acceptance.sh"`。它固定 `VisualSteeringSftAcceptance` namespace，最多1800秒；超时先TERM，让driver执行cleanup，90秒后仍未退出才结束这个driver进程组。正常训练/异常退出均立即进入清理，未额外等待。

`acceptance_driver.py` 是验收和正式训练共用driver，支持`--config-name/--namespace`；退出调用Dojo已验收的 `legacy_ops.cleanup_namespace()`，以同Ray job、精确namespace、进程UID定位本次actors，先worker后manager清理，最后仅断开driver。没有Ray stop。每次在training/runs下独立保存 `driver.log / resolved.yaml / driver-identity.json / owned-cleanup.json / outcome.json / exit_code.txt`。

外层队列在wrapper返回后续回GRPO；CPU权重核验可以随后执行 `verify_sft.py --mode checkpoint`，此时不加 `--forward`，不占卡。GPU重载forward只在相应后续slot执行。wrapper不自行编辑或启动GRPO队列。
