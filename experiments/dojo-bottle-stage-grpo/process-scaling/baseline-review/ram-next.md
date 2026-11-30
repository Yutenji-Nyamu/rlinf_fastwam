# Dojo 丢瓶子 GRPO：主存能帮哪一步

11 月 30 日 21:21 的 128 局正式采样中，整机可用主存 1,643 GiB，我方主要进程合计约 109 GiB，交换区占用为零。可以多用主存。优先看能否让同样的 256 局少等几次、少启动几次，再决定值得多用多少。每轮 256 局按双卡各 32 环境执行，共四批。下列实测来自此前 128 局版本，256 的实际整轮收益待测。[资源和对照数据](ram.md)

## 框架的几个开关各管什么

| 设置 | 实际含义 | 在这次训练中的作用 |
|---|---|---|
| Actor、Rollout 阶段卸载 | 模型暂时不用时把权重等放进主存，需要时再搬回显卡 | 已开启。采样时给 Isaac 腾显存，参数更新时给训练模型腾显存。搬运本身要耗时。第 63、64 轮权重同步为 12.2、6.3 秒，这个计时包含同步逻辑，不能当作纯搬运时间。 |
| FSDP 的 `cpu_offload` | 参数更新期间也可把参数、梯度放在 CPU | 属于另一个开关。当前更新约 41 秒，单独打开它可能增加传输。切实扩大并发或消除显存瓶颈后，才有潜在端到端收益。 |
| 环境卸载 | 由具体仿真器实现释放资源、保存或恢复状态 | 我们的 Dojo 客户端此函数为空；实际的 Isaac 进程在一批最后一个动作块返回后就退出，显存随之释放。再启用一个配置不会把正在计算的物理世界或三路相机驻留到主存。 |

官方 LIBERO π0.5 示例把 Actor 和 Rollout 两项卸载都关闭。两卡与仿真共用时，本地配方选择阶段卸载。上游三种环境给出的参考也不同。

- **LIBERO** 在 MuJoCo 子进程中有读出状态、设定起始状态和重建环境的接口。其 RLinf 环境类未实现整套渲染资源的 CPU 卸载。[环境类](https://github.com/RLinf/RLinf/blob/main/rlinf/envs/sim/libero/libero_env.py) · [子进程接口](https://github.com/RLinf/RLinf/blob/main/rlinf/envs/sim/libero/venv.py)
- **RoboTwin2、官方 RoboDojo** 的 `offload` 分别调用关闭环境、关闭并结束评测 Worker，主要用来释放显存。[RoboTwin2](https://github.com/RLinf/RLinf/blob/main/rlinf/envs/sim/robotwin/robotwin_env.py) · [RoboDojo](https://github.com/RLinf/RLinf/blob/main/rlinf/envs/sim/robodojo/robodojo_env.py)
- **ManiSkill** 在启用保留状态时会取出快照，重启 Worker 后加载。这更接近在主存中保留当前一局。要让 Dojo 中途也能这样恢复，需要覆盖瓶子与机械臂的位姿和速度、任务阶段、控制器及相机状态。我们目前可直接利用每批自然结束的交界处，成本更低。[ManiSkill 实现](https://github.com/RLinf/RLinf/blob/main/rlinf/envs/sim/maniskill/maniskill_offload_env.py) · [我们的 Dojo 客户端](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/rlinf/envs/robodojo/robodojo_env.py)

## 按 256 局的新设置排序

| 可以尝试什么 | 可省的时间和代价 | 最短的有效验证 |
|---|---|---|
| **① 同一轮内让 Isaac 程序连续服务四批，每批照常新建布局** | 现状每批都结束 Isaac 并重新启动。每轮四批之间有三个边界，按每次约 20 秒，最多省约 1 分钟。每批原有的验稳、相机预热仍执行；更新前照常释放最后一批的进程。 | 首先在一个进程上连续做四批。比第二至第四批首帧、机械臂动作、进瓶时刻、耗时和显存走势。已有独立 Dojo 集成遇到软重置累计渲染资源和场景状态差异，在同一线程完整关闭并重建场景；可先复用这一做法。[对方的复现记录](https://github.com/worv-ai/vla-evaluation-harness-public/blob/main/docs/reproductions/robodojo.md) |
| **② 更新模型时准备下一轮第一批场景** | RLinf 自带 `runner.overlap_env_bootstrap`。第 63 轮更新 41.62 秒，第 64 轮首批双卡就绪用 89.0、89.5 秒。两者若能完全并行，在这次真实交界处最多省 41.62 秒。256 局版要重新量这两段。 | 先试相邻两个普通轮，只预取布局、复位、首帧；同步新权重后才采首个动作。独评前、本次恢复首轮按正常流程启动。Dojo 训评共用仿真端，若在预取后切评测，场景会被替换。另要测新出现的 Actor 更新和仿真启动同时占显存的峰值。[RLinf 调度](https://github.com/RLinf/RLinf/blob/main/rlinf/runners/embodied_runner.py) · [环境首帧预取](https://github.com/RLinf/RLinf/blob/main/rlinf/workers/env/env_worker.py) |
| **③ 每卡同批多跑一些环境** | 它可能直接减少整轮的采样批数。历史每卡 4×8 已比 1×32 快；加到五个进程时最慢分组未变，固定动作回放耗时约 66 秒、显存却增至 73.3 GiB。若试每卡 64 局，256 局可压至两批，同时需要更多相机与仿真显存及更宽推理。 | 保持四个仿真进程，先测一个 16 局进程的增量以及模型 64 路推理峰值，估算能否同时容纳；再做小量闭环。主存的余量已足够，决定是否值得的是显存峰值和真实吞吐。[同卡多进程实测](ram.md) |
| **④ 共享主存传图，或异步写检查点** | 对于八局三路图，共享主存短测每次约省 37–41 毫秒。以 256 局的四批估算理想约 2.2–2.4 秒/轮。异步写盘只可能隐藏当前同步写入耗时；Linux 已有大量可回收文件缓存。 | 传图已有两次 CPU 实测。异步保存优先取实测阻塞时间，确有收益再用 PyTorch 后台写入，等写完才发布恢复点，至多保留一次在途写入。[共享内存](https://docs.python.org/3/library/multiprocessing.shared_memory.html) · [PyTorch 异步检查点](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html) |

四批复用和预取是两个可独立开关的实验，各自先用短测检查图像、动作和耗时。当前原生服务会在新一批请求到达时重启，并在上一批结束时关闭子进程，所以跨批复用涉及这两处生命周期。CPU 工作线程从每个进程 32 改 16 则已用相同动作测过，整批只快 0.3%；它调的是单个进程内部线程池，不能替代已经有效的多进程并行。[项目实配](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/434cd7b8b1acc33314c0778e3bb8c075c48a8265/experiments/dojo-bottle-stage-grpo/formal.yaml) · [官方 π0.5 实配](https://github.com/RLinf/RLinf/blob/main/examples/embodiment/config/libero_spatial_grpo_openpi_pi05.yaml) · [Isaac Sim 性能手册](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/reference_material/sim_performance_optimization_handbook.html)

## CPU 复核：哪两轮可以把开局和训练重叠

复用 1 机部署代码的首帧预取函数、下一轮消费首帧的分支和 Dojo 实际动作分片函数，给场景代次加标签，在 CPU 上重放正式记录里的五个相邻轮次。它验证函数调用和场景是否对应；计时取自运行旧版 128 局时的真实训练记录，正式任务当时关闭了预取。[复核脚本](bootstrap_replay.py) · [逐例结果](bootstrap-replay.json)

| 训练交界 | 已记录的调用顺序 | 直接开启 RLinf 预取 | 只在普通轮启用 |
|---|---|---|---|
| 第 63→64 轮 | 更新后直接继续训练 | 首帧、场景一致，可接收每卡 32 局的动作 | 同样通过。更新 41.62 秒；下轮双卡首批开局 89.50、88.96 秒，上限 41.62 秒 |
| 第 2→3、20→21、40→41、60→61 轮 | 更新后独评，再训练 | 四例均重现动作宽度错误。下一轮取到的是提前保存的训练首帧，现场已被每卡 16 局的独评替换，训练却发送 32 局的动作 | 四例均通过。评测结束后照常重置为 32 局训练场景，再看首帧 |
| 从检查点新启服务 | 新环境 Worker 内没有预取首帧 | 新一轮首次采样走完整训练重置 | 同样通过。该处是 Worker 初始状态的 CPU 对照 |

本机标准 Runner 先启动模型更新与预取，等待两者后才检查独评。Dojo 增设的第 2 轮独评也在这一步触发。训练和独评的首帧各有自己的通道，两者却共用同一张卡的原生仿真服务。需要让 Runner 在已排定独评或交接时跳过本次预取；单纯清除缓存变量仍会在训练通道留下已发送的首帧。最省事的实机 A/B 是相邻两个普通轮，保留同一模型和布局，核验首帧、同步新权重后的第一组动作、显存峰值，以及从上一轮进入更新到下一轮拿到首组动作的墙钟时间。

同一轮连续使用 Isaac 的参考项目和本机均用 Isaac Sim 5.1、RoboDojo 的 EvalEnv。对方实际在 H100、Charliecloud、驱动 580.95.05 上验证，分组为 1 或 10 个评测环境，其接口按评测布局顺序跳过失败场景。本机训练还要保留八局同布局和阶段记录，可直接借鉴的部分是：固定创建线程、批间关闭场景、保持 SimulationApp 存活；不能将对方的整套评测调度器作为现成 GRPO 训练组件。对方 35 次稳定重置的任务是盖积木；丢瓶子的速度与行为需要本机对照。[参考实现的生命周期](https://github.com/worv-ai/vla-evaluation-harness-public/blob/main/src/vla_eval/benchmarks/robodojo/benchmark.py#L509-L516) · [作者逐项测试](https://github.com/worv-ai/vla-evaluation-harness-public/blob/main/docs/reproductions/robodojo.md#integration-findings-validated-empirically)

另已实现独立八局的[四批复用试验](ram-pilot/reuse_pilot.py)。[CPU 对照](ram-pilot/cpu-result.json)通过四次清场、重建及最终释放。GPU 净收益要把批间清场算进墙钟，并核对首帧、同动作下的状态以及显存峰值。[同布局比较脚本](ram-pilot/compare.py)
