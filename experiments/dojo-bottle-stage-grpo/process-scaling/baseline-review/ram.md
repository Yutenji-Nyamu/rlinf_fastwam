# Dojo 丢瓶子 GRPO 如何利用主存

每轮 128 局，双卡各跑 32 局，分两批采完。11 月 30 日 21:21 正式采样期间，整机共 2,015.51 GiB 主存，可用 **1,643.14 GiB**，交换区占用为零。我方四类进程按 PSS 合计 **109.21 GiB**，其中仿真及辅助进程 67.31 GiB、训练模型 29.15 GiB、推理模型 8.29 GiB、环境 Worker 4.46 GiB。PSS 按比例分摊共享页。整机文件缓存有 1,362.89 GiB，可回收部分已计入可用主存。[正式采样快照与两次传图计时](ram-ipc.json)

## 已经用主存换来了什么

下表按同样的布局回放动作，32 局共执行 6,400 个动作步。主存按 PSS 计，共享页按比例分摊。显存列是回放时的整卡峰值，正式训练曾测到四进程整卡峰值 72.4 和 72.8 GiB。[原始对照、测量口径与闭环结果](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/docs/performance/DOJO_PROCESS_SCALING.md)

| 每卡如何分工 | 仿真进程主存 | 实际消耗 CPU 核数 | 整卡显存 | 同量动作执行 |
|---|---:|---:|---:|---:|
| 1 进程 × 32 局 | 17.9 GiB | 1.2 | 36.3 GiB | 226 秒 |
| 2 进程 × 16 局 | 24–25 GiB | 2.6–2.7 | 44 GiB | 113–121 秒 |
| **4 进程 × 8 局，现用** | **46–48 GiB** | **5.7–5.8** | **62 GiB** | **66–69 秒** |
| 5 进程，共 32 局 | 43.3 GiB | 6.2 | 73.3 GiB | 66 秒 |

第五个进程分担了两个半组，仍有三个进程各带八局。模型要等最后一个进程交齐观测才能决定下一步。八进程容量测试装到第六个四局进程时已用 75.0 GiB，再加一个同类进程约需 9.8 GiB，彼时整卡只剩 4.7 GiB。按最后两次增量估算，装齐八个约需 95 GiB；当时没有测得八进程的速度。相同动作回放的完成配置逐局阶段与终止标记均一致。让冻结策略闭环运行，四进程和五进程分别为 15/32、14/32。

## RLinf 的设置，哪些在这套实现里生效

RLinf 的通用具身配置默认对 Actor 和 Rollout 开启阶段卸载、流水段数设为 1。具体配方会覆盖通用值，例如官方 LIBERO π0.5 GRPO 显式关闭两端卸载、每轮采 8 批；Dojo 实配启用两端卸载、每轮采 2 批。下面按 Dojo 部署版本解释。[官方通用配置](https://github.com/RLinf/RLinf/blob/main/examples/embodiment/config/base/embodied_rl.yaml) · [官方 π0.5 GRPO 配方](https://github.com/RLinf/RLinf/blob/main/examples/embodiment/config/libero_spatial_grpo_openpi_pi05.yaml) · [Dojo 实际配方](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/434cd7b8b1acc33314c0778e3bb8c075c48a8265/experiments/dojo-bottle-stage-grpo/formal.yaml)

| 位置 | 当前作用 | 对本任务的判断 |
|---|---|---|
| Actor 与 Rollout 的 `enable_offload` | 两处均已启用。Actor 将优化器、权重和梯度按阶段放到 CPU，更新时再载入；HF Rollout 采样前加载策略，采完一整轮才卸载。 | 采样过程中仍需同时容纳推理模型和仿真器。FSDP 的 `cpu_offload` 是更新期间的另一项设置。参数更新仅约 41 秒/轮。 |
| `weight_syncer.patch.snapshot_device: cpu` | 上一版权重的快照存在主存，仅传变化部分。 | 已使用 RLinf 推荐配置。第 63、64 轮的权重同步用时分别 12.2、6.3 秒。 |
| 环境 `enable_offload` | 本实配顶层 `env.enable_offload` 为 true；Worker 读取的 `env.train.enable_offload` 与 `env.eval.enable_offload` 都是 false，缺省也取 false。Dojo 客户端 `offload()` 函数体为空。 | 独立 Isaac 进程每批结束后退出释放显存。要把某类场景数据搬到 CPU，还需后端实现。 |
| `rollout.pipeline_stage_num` | 上游可以让仿真和模型推理交错。当前每卡只有一个 32 局的原生服务入口。改成 2 后，两个环境 rank 各建两个 16 局实例，现有 GPU 路由会将四个逻辑实例发往两个固定入口。 | 需要独立端点、按阶段路由和动作批宽支持。当前每轮预测约 22 秒，相当于 14.7 分钟的一轮里约 2.5%。另一项 `runner.use_training_pipeline` 在该版本要求 GAE。 |
| `env.train.rollout_epoch` | 从 2 改 4，每轮从 128 局变为 256 局，仍然同时跑 64 局。 | 这是学习预算实验。想减少同样 128 局的串行批数，应联动设置 `total_num_envs` 和每卡原生容量。 |
| `runner.overlap_env_bootstrap` | 框架缺省 false，本次 false。只有明确开启、训练环境 `enable_offload=false` 且尚有下一轮，才会在当前 Actor 更新时预取下轮训练第一批的开局观测。 | 本配置满足环境条件。每轮最多隐藏本次约 41 秒更新。独评发生在预取之后；Dojo 的训评共用同卡原生服务，试用时要看跨独评首帧是否仍与场景一致，以及同时加载 Actor 和仿真器时的显存峰值。 |

来源可对照 [RLinf 具身配置](https://rlinf.readthedocs.io/en/latest/rst_source/guides/embodiment_config.html)、[CPU 权重快照](https://rlinf.readthedocs.io/en/latest/rst_source/extending/weight_syncer.html)、[流水线前提](https://rlinf.readthedocs.io/en/latest/rst_source/guides/training_pipeline.html)及[当前 Dojo 客户端](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/rlinf/envs/robodojo/robodojo_env.py)。

## 哪个方向值得继续

1. **更多环境共用现有进程。** 可以保持每轮 128 局、每组 8 局，试双卡一次各跑 64 局，每卡仍开 4 个进程，各带 16 局。需要同时设置全局训练环境数 128、采样批数 1、原生每卡容量 64，保留独评配置。优势是两批重置变一次，现有普通轮每批开局约 68 秒，服务启动另约 20 秒；新批变宽后的重置时间需单测。历史二进程 × 16 局的短回放已用约 44 GiB。以容量试验约 10 GiB 的起始占用粗估，四进程 × 16 局的仿真回放整卡约 78 GiB，正式推理还有额外峰值。先量一个 16 局进程和真实 64 路模型的峰值，再决定整卡是否装得下。这是容量估算，不能当作已经取得的整轮收益。
2. **用共享主存传相机画面。** 每个八局进程一次传三路 RGB 和关节状态，共 22.12 MB。两次独立 CPU 短测中，原套接字发送数组与共享主存传输的中位数分别为 **44.9→4.32、42.63→5.23 毫秒**，每次每种方式各计 24 次。两次短测均在各自首个预热往返逐元素核对，两种方式的接收数组均与原输入一致。若每个决策在关键路径省 37–41 毫秒，两个批次、每批最多 14 次决策、另加两次开局，折算约 **1.1–1.2 秒/轮**。该数仅覆盖实测的一段传输；接入正式训练还需计合并与进程同步。[传图实测](ram-ipc.json) · [Python 共享内存](https://docs.python.org/3/library/multiprocessing.shared_memory.html)
3. **保留独立物理与视觉核验。** CPU 物理后端、碰撞网格简化和相机变化都会影响抓持；主存可以容纳更多 CPU 进程，但更换求解后端需要重新验证物理轨迹和训练效果。官方还提供内存建场景开关，主要面向大量环境的建场景开销；本任务每个进程八局，开局的大头含物理验稳、相机预热，内存建场景只能改善其中的建场景部分。[Isaac Sim 性能手册](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/reference_material/sim_performance_optimization_handbook.html) · [Isaac Lab 内存建场景](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/how-to/optimize_stage_creation.html)
