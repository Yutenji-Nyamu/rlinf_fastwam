# 12月3日运行恢复与吞吐核对

本页记录 GRPO 原生仿真退出后的恢复路线，以及视觉＋完整文字 SFT 的短测计时口径。任务与数据主线见 [04](04_BASELINE_AND_ENGINEERING_TREE.md)，agent 监视和恢复示教接口见 [10](10_AGENT_TOOLS_AND_RECOVERY.md)。

**当前路线（12月4日）：** 用户已确认应用精度修复并从头重训。旧版停在完整CP154；新部署`bottle-time256-fp32-56`从原始Dojo权重起步，256局/G8/噪声0.5/LR5e-6/奖励/每轮两次更新/300轮均保持。FP32保存可训练参数及Adam状态，FSDP前向仍沿各模块原计算dtype。初始固定32局为18/32；首轮完整CP1已核实。两局在线自然采集结束，00:11从CP1加载接回GRPO。[修复源码与回执](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/352ddab8ca2236cce4e95b1c1e3a89e5e7a4ef0a/experiments/dojo-bottle-stage-grpo/process-scaling/dec03/precision-launch/README.md)

首次接入遇到`float != BFloat16`：Gemma原代码根据q_proj的存储dtype决定是否转换输入，新主参数为FP32使该判断跳过了原BF16转换。现已在相同前向入口按原计算dtype转换suffix activation，保留原norm/条件dtype。原owner归档失败日志并自动重启。23:54已完整保存新CP1，两次Adam更新；原BF16动作专家矩阵的FP32主参数99.9995%已变化，两份Adam状态均为FP32且有限，冻结VLM逐值相同。[真实检查点核验](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/352ddab8ca2236cce4e95b1c1e3a89e5e7a4ef0a/experiments/dojo-bottle-stage-grpo/process-scaling/dec03/precision-launch/first-update-verified.json)

此前现场（21:12）：旧GRPO完整CP149；batch短测在CP146后接卡、20:09交还，新CP147已验证恢复。[交还回执](../../../exports/visual-steering-1202/public/grpo-return-batch-1203.json) · [当时现场](../../../exports/visual-steering-1202/public/server-delivery-1203.json)

**旧实验曲线（保留至149轮的已交付图）：** 固定32局独评CP140为17/32，最高CP70为24/32，起点17/32；最近5轮训练均值28.7%。旧版最终停在CP154。[旧曲线](../../../exports/visual-steering-1202/public/grpo-1203/curves.html) · [旧逐轮数据](../../../exports/visual-steering-1202/public/grpo-1203/curve-data.json)

**本次交还已闭环：** 两局自然采集于00:09结束，GRPO于00:11从新CP1加载，00:41:23完整保存新CP2（合并权重＋两个训练分片）。旧实验曲线保持历史口径；新实验另记从0开始的训练/独评曲线。

新第1/2轮训练成功49/256、47/256；固定独评起点18/32，第2轮17/32。CP2两份Adam有效step4、FP32且有限，q_proj主参数FP32；这是从CP1实际恢复后产生的新更新。[当前两轮数据](../../../exports/visual-steering-1202/public/fp32-grpo-curves-1204.json) · [现场回执](../../../exports/visual-steering-1202/public/delivery-status-1204.json)

![FP32主参数新实验：训练与固定独评](../../../exports/visual-steering-1202/public/fp32-grpo-curves-1204.png)

**更大batch实测：** B16/32/64分别22.60/31.11/29.21窗口每秒，B32最快，每卡整卡峰值68.8GiB、GPU活跃率约91%。三项各4次更新、全部清理完成，slot含启动/清理总计345.8秒；B64吞吐没有继续提升。用户已选B32/每卡16/累积1，保留50k更新；队列仅有sidney_visual，等待采集与完整joint，在GRPO前。[实测明细](../../../exports/visual-steering-1202/training/GLOBAL_BATCH_BENCHMARK.md)

点式统一的原464帧样例、1193帧受控恢复sidecar已通过原loader。新增操作/接触点与抓点共用圆；按铃、开盖、抓放3局417帧通过同一loader及续建检查，5局881帧合并通过。旧/新RPent针对性检查15/13项通过。2500局语义标注已四路后台运行，23:50现场207局有标签，完整joint尚在准备。[操作样例检查](../../../exports/visual-steering-1202/public/operation-joint-check.json) · [适配器检查](../../../exports/visual-steering-1202/public/contact-adapters-check.json)

CPU 检查旧 CP148 发现动作专家 BF16 矩阵自起点仅 4.57% 元素改变，FP32 动作专家参数有 99.10% 改变，实际 Adam 状态也为 BF16。本次先修精度，采样沿用 256。[六版历史、末段失败与 512 候选](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/eea29a2a18c9e83490f5f5cff453a04260394336/experiments/dojo-bottle-stage-grpo/process-scaling/dec03/README.md)

## GRPO：让原生进程退出及时传回 owner

此次故障链为：`native-g5-p3 exited -11 before describe` → 上层等待该卡 reset 响应 → 直到现有3600秒 reset预算到期才报 `Dojo reset timed out on GPU 5`。现场保存的最后训练表为 step 122。原生分片退出已经发生，旧 owner 此时仍阻塞于 `wait(formal_driver, None)`。

原有进程关系如下：

```text
pair owner
 ├─ stable native supervisor（每张卡一个）
 │   └─ 当前波次 native server / shards
 └─ formal driver → RLinf EnvWorker → native RPC
```

正常波次结束时，native child 返回75，稳定 supervisor 启动下一代并继续存活。其他退出码会使 supervisor 退出。新增修改只让 owner 在等待非 native 子进程时，每次至多等待5秒，顺便检查它原本已持有的 supervisor；发现 supervisor 退出便抛出原异常路径。

随后由**原 owner 的 finally**结束本次已登记进程，清理带本 owner 标记的残留子孙并写 `released.json`，既有队列继续 cleanup/retry。这次补丁没有新增看护进程，也没有把 reset 预算改短；5秒是等待过程中检查 supervisor 的间隔。正常75换代仍由原 supervisor 处理。

实现与验收：

- [补丁脚本](../../../exports/visual-steering-1202/ops/native-wait/patch_pair_owner_wait.py) 只替换 `wait(p, seconds)`，以源文件 SHA256 定位，重复应用保持同一结果。
- [6项 CPU 检查](../../../exports/visual-steering-1202/ops/native-wait/test_pair_owner_wait.py) 覆盖 supervisor 退出、75换代、正常完成、原 timeout 行为及两种直接等待分支。服务器已通过并应用，回执见 [该补丁说明](../../../exports/visual-steering-1202/ops/native-wait/README.md)。
- 新函数在下一次 owner 启动时生效；原运行中 owner 的函数保持不变。此前原有 retry 后已经产生 checkpoint 123，并在该检查点交出已安排的 SFT/行为短测位。

本地证据索引：`grpo-retry-cause.out` 保存原生 -11 与 reset timeout；`native-reset-source.out` 保存 RPC deadline 实现；`pair_owner_1203.py`、`native_supervisor_1203.py` 保存原 owner/supervisor 源码；`native-wait-applied.out` 保存最小 diff 与应用回执；`online1203-snapshot11.out` 保存 checkpoint 123、短测位完成和交还结果。原始现场文件保存在本项目 private 目录。

### 保存下一次崩溃的底层日志

源码区分了两类日志：owner 的 `launch()` 以 `open("x")` 创建顶层 `native-g5.log`，稳定 supervisor 的各代子进程继承它；`native_shards.spawn()` 却对每个 `native-g5-p{i}/simulator.log` 使用 `open("w")`，下一代会覆盖该分片的底层日志。因此仅保留顶层 -11 摘要仍不足以定位原生崩溃。

[新增归档补丁](../../../exports/visual-steering-1202/ops/native-wait/patch_native_failure_logs.py) 放在稳定 supervisor 的 `child.wait()` 返回后。只有返回码既非0也非75时，读取本部署已知的 `native-g{gpu}.json`，从 `output` 与 train/eval 分片数精确生成日志路径，并复制本卡顶层日志与各分片 `simulator.log`。副本留在各自同目录，后缀为 `.failed-<time_ns>-generation<N>.log`；正常完成和75换代不归档，复制失败保持原退出码与原收尾路径。

[3项 CPU 检查](../../../exports/visual-steering-1202/ops/native-wait/test_native_failure_logs.py) 使用实际补丁函数和临时日志，分别验证精确复制、0/75无副作用、复制失败仍返回原失败码。服务器3项已通过，补丁已应用；修改后源码 SHA256 为 `aa93417ca46cf0e8ff68d2d75e5af4edcd8cadd4a94e676d7762b218df7d893f`，下一次 supervisor 启动后生效。

退出传播修复解决了已死仿真仍占着 reset 等待的问题；日志归档为下一次崩溃保留诊断材料。**原生 -11 段错误本身尚未根治**，下一步依据保留下来的分片日志定位。

## 恢复示教已成功执行、导出并加载

[原生记录的3项CPU检查](../../../exports/visual-steering-1202/inference/test_recovery_capture.py) 已通过，包含独立 `perturbation` 段的实际动作记录。新教师生成器与driver已部署：候选JSON提供基于当前图像的 `recovery_instruction`，teacher段使用该纠正语言，同时保留 `original_instruction` 与来源；policy/prefix仍使用原任务文字。旧程序没有新字段时记录 `instruction_source=original_task`。具体采集链见 [10](10_AGENT_TOOLS_AND_RECOVERY.md)。

slot07已完成实际成功恢复：重放成功reference前100动作，主动开爪10动作，教师继续1193动作；环境`take_action_cnt=1303`，`eval_success=true`。首轮服务器Codex请求150秒超时，未使用其候选；成功执行的程序由根窗口Codex依据真实drop图像和reference动作63/142编写。[实际回执与关键帧](../../../exports/visual-steering-1202/public/recovery-example-1203.json) · [图像预览](../../../exports/visual-steering-1202/public/recovery-example-1203.png)。

成功teacher段独立导出1193帧，保存三相机、动作前state、实际action、原任务和具体纠正语言；0起始的教师段帧447抓、1190放，1191帧有标记。该段已转为LeRobot v2.1，并通过原OpenPI loader：三图各`[1,3,224,224]`、state `[1,32]`、动作 `[1,50,32]`，沿Sidney原统计，`finite_batch=true`。[加载回执](../../../exports/visual-steering-1202/public/recovery-loader.json)。

公开reading JSON的`actual_execution_counts`明确区分`prefix_replay=100 / perturbation=10 / teacher=1193`。旧receipt的`policy_actions=147`与`policy_status`描述reference回合；此次恢复没有再调用VLA。后续driver增加来源、reference和replayed独立字段，原轨迹和原始receipt不改写。

**交还已闭环（12月3日）：slot07于13:08释放；GRPO在13:10:28从CP124恢复，并于13:26:55完整保存CP125，随后继续下一轮。** 合并权重8,526,574,644字节，两份续训分片各约10.15GB；已核完整标记、三份文件和当前driver身份。[新检查点回执](../../../exports/visual-steering-1202/public/grpo-return-1203.json)。

## SFT：每次计时包含哪些工作

测量入口是 [benchmark_entry.py](../../../exports/visual-steering-1202/training/benchmark_entry.py)，沿原 `SFTRunner` 启动；[测量 worker](../../../exports/visual-steering-1202/training/visual_sft_benchmark_worker.py) 只包住原 `FSDPVlaSftWorker.run_training()`，每个配置执行4次更新，不保存检查点。

短测使用已准备的 A2B clean100 marked 数据、同一 Sidney 基座和物理5/6卡；实际配置保留FP32主参数/优化器、BF16前向及global16。micro1/2/4/8均已完成4次更新。

| 每卡 micro batch | 卡数 | 每次更新累积次数 | 配置的全局样本数 | 更新2–4平均耗时 |
|---:|---:|---:|---:|---:|
| 1 | 2 | 8 | 16 | 4.673秒 |
| 2 | 2 | 4 | 16 | 2.084秒 |
| 4 | 2 | 2 | 16 | 1.130秒 |
| 8 | 2 | 1 | 16 | 0.6403秒 |

完整调用路径为：

```text
cuda.synchronize → 开始计时
 → for each accumulation: next(data_iter) → forward → loss/accum → backward
 → optimizer_step → zero_grad → scheduler.step → metrics all_reduce
 → cuda.synchronize → 停止计时
 → 写本rank的JSONL并关闭文件 → 返回metrics
 → SFTRunner等待两rank返回 → 下一次更新
```

对应原源码为 [`FSDPSftWorker.run_training`](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/46163a54d78cee2b18212d45915cb6155e9fbf4f/rlinf/workers/sft/fsdp_sft_worker.py) 和 [`SFTRunner.run`](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/46163a54d78cee2b18212d45915cb6155e9fbf4f/rlinf/runners/sft_runner.py)。`loss.detach().item()` 在每个 micro batch 取数；`grad_norm`、各 micro batch 的平均 loss 经同步规约后才返回。测量 worker 直接写 `rank0.jsonl/rank1.jsonl`，没有把 loss 放进异步 callback 队列后提前结束计时。

batch 配置从 `cfg.actor.micro_batch_size` 进入原官方 loader：RLinf 先传 `micro × world_size` 给 OpenPI；OpenPI 的 PyTorch loader 按已初始化的分布式 world size 划分，并使用 `DistributedSampler(drop_last=True)`。原 `sft_forward` 对整批 observation/actions 执行前向并对 loss 求均值，没有选取 batch 的第一个样本。worker 的 `gradient_accumulation = global_batch_size // micro_batch_size // world_size`，一次 `run_training` 在整个循环后只做一次 optimizer update。

已读取三个运行目录的 `resolved.yaml`、两rank全部 JSONL 与 `driver.log`：两rank的实际 `local_batch_size` 分别为1、2、4；每次 SFT forward 的原有日志在三组分别出现64、32、16次，恰为 `2 ranks × 4 updates × accumulation(8/4/2)`。没有非有限梯度跳过更新的日志。两rank每步归约后的 loss/grad_norm 相同且有限，driver 的 `time/training` 与每rank同步计时一致。因此本批速度对应完整16样本的optimizer更新。

[汇总脚本](../../../exports/visual-steering-1202/training/summarize_benchmark.py) 检查两rank各有1–4步记录、相同 micro/global batch 和正确累积次数；计时取每一步较慢 rank，排除第1次更新后对2–4步求平均。表内是更新区间耗时，初始化、服务启动、检查点写盘和进程清理另由 slot 的整段耗时记录。

micro1/2/4首步分别约32.64、33.41、30.63秒；表格只统计各组后续更新。micro8的第2–4步分别约0.663708、0.639329、0.617908秒，均值0.640314882秒，即24.9877样本/秒，在该区间约为micro1的7.30倍、micro4的1.76倍。上述是global16阶段的历史对比；当前正式base为micro16/global32/累积1，历史acceptance保留显式micro1，50k优化日程保持原配方。

## 显存记录怎样读

micro1/2/4的 `max_memory_allocated` 均为40,999,513,088字节，约38.18 GiB；`max_memory_reserved` 按rank/配置约72.09–74.81 GiB。micro8的rank0/1 allocated分别为40,865,760,768 / 40,866,186,752字节，均约38.06GiB；reserved分别为71,533,854,720 / 70,707,576,832字节，即66.62 / 65.85GiB。测量前调用 `reset_peak_memory_stats`，随后包住一次完整更新。

PyTorch 的 [allocated峰值](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_allocated.html) 统计张量占用峰值；[reserved峰值](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_reserved.html) 统计缓存分配器持有的峰值。重置峰值计数不会清空原缓存池。当前数据的固定模型、梯度和优化器内存也在allocated内；激活内存需要结合实际 batch 与各阶段分配观察，不能把reserved直接当成某个micro batch的激活需求。

动态现场以最新 slot 和原rank日志为准；测量范围与后续核查统一记在 [RESEARCH_CAVEATS](RESEARCH_CAVEATS.md)。
