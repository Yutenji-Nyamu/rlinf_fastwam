# Dojo 丢瓶子四进程加速记录

深圳 1 机双 H100，π0.5 四阶段 GRPO，2026-11-29。每卡把 32 局从一个仿真进程拆成四个，每进程八局，同布局的八个样本放在一起，策略仍按原批量推理。每轮 128 局、每局上限 700 个动作、每 50 步重新看图。**普通轮中位耗时从 37.9 降到 16.2 分钟，同样时间可以完成约 2.33 倍的训练轮数。**

## 怎么找到的，为什么选四进程

原来一轮约 38 分钟，参数更新只用 40 多秒。跟踪仿真进程发现，物理结果返回后，一部分场景更新和逐局工作集中在一个 CPU 主线程。我们以前在 RT2 拆分仿真进程有过收益，RoboScope 也将仿真进程数与模型副本数分开调。于是固定总局数、逐局动作和模型批量，只增加仿真进程。[本机主线程与 RT2 对照](DOJO_PARALLELISM.md) · [RoboScope 的 Dojo 实测](https://github.com/MINT-SJTU/RoboScope-Kit#robodojo)

| 每卡配置 | 同样 6,400 个动作的纯执行 | 整卡峰值显存，回放时 |
|---|---:|---:|
| 1 个进程 × 32 局 | 226 秒 | 36.3 GiB |
| 2 个进程 × 16 局 | 113–121 秒 | 43.8–44.1 GiB |
| **4 个进程 × 8 局** | **66–69 秒** | **61.8–61.9 GiB** |
| 5 个进程，8/8/8/4/4 局 | 66 秒 | 73.3 GiB |

四进程在正式采样时整卡峰值为 **72.4、72.8 GiB**。固定动作回放的 32 局逐动作阶段奖励、终止标记均一致。冻结策略看新画面连续行动时，两、四进程分别成功 16/32、15/32，平均都投进 3.28 瓶，但 15 个布局的成败互换。学习效果继续在同一个独评设置下比较。[进程数、闭环和容量对照](DOJO_PROCESS_SCALING.md)

## 正式训练与独评怎么读

单进程参考取同样开启几何缓存的第 6–8 轮。四进程第 1、3、4 轮分别用 **16.24、16.06、16.22 分钟**。第 2 轮总用 47.07 分钟，其中独评 30.47 分钟。截至 21:57 已写完第 4 轮检查点。原模型与第 2 轮在固定 32 局中分别成功 **19、18 局**，平均投进 **3.38、3.41 瓶**。[逐轮计时、成功数与原模型对照](../../experiments/dojo-bottle-stage-grpo/process-scaling/round-timings.json)

| 普通轮，第 1、3、4 轮均值 | 分钟 | 里面的工作 |
|---|---:|---|
| 物理引擎步进 | 5.73 | 推进碰撞、抓持和关节运动，取回结果，通知场景更新 |
| 启动和重置 | 5.25 | 两批从启动到发起重置共 1.44 分钟，实际重置 3.81 分钟 |
| 动作控制和投瓶判定 | 2.28 | 控制及动作调用其余开销 83 秒，其中插值 7.5 秒。任务判定另用 54 秒 |
| 模型推理和更新 | 1.08 | 推理 24 秒，更新 41 秒 |
| 显式渲染和其余 | 1.83 | 训练执行期间的相机同步约 19 秒，其余含仿真外层、通信及轮末收尾 |

上述分解按实际经过的时间计算。每批取最后收完的一张卡，卡内取执行与观测时间合计最长的分片，两批相加。原生计时存在嵌套，物理写入约 8 秒、外层状态更新约 2 秒，另计在末行。采样内的推理只计一次。重置内的物理和渲染归入重置。

**两种模式都每 50 步问一次模型，都逐动作推进物理、检查进度和终止。** 训练只在查询帧和必要的终止帧渲染。独评在动作间还逐步调用原生相机同步，等待新帧，通常无需将这些中间图像复制给策略。独评每卡一个原生进程，计分 16 局、初始化容量 32。两边都已复用同一次投瓶判定的几何投影，刚体固定形状缓存目前只在训练启用。两次原生独评各用约 30.4 分钟，其中渲染约 16.6 分钟、物理约 7.7 分钟。[原生接口](../../tools/dojo_grpo/native_entry.py) · [Dojo 相机同步](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/camera_manager/capture/render_sync.py)

## 后续优先级

1. **独评先对照按块渲染。** 固定同一检查点、32 个原布局、逐局噪声、进程数和场景容量，只在下次查询或必要终止点出图。比较耗时、完整成功、平均瓶数和逐局翻转。若缩短渲染一半，每次约省 8.3 分钟，摊到十个训练轮约 50 秒/轮。这是估算。同一改动在倒液体训练曾使整轮从 69.8 降到 51.9 分钟。若要切换日常独评，先让原模型和一个训练后检查点各跑两种设置，看训练前后的差值能否复现。旧成绩与最佳点可用原生设置复核。压缩到实际每卡 16 个场景、再试两个进程各带八局，可随后单独比较。[倒液体渲染对照](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4762c5dd53825250003202d7b572e813acc5b874/experiments/dojo-pour-render-ab/measured.md) · [Dojo 的槽位填充](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/src/eval_client/eval_env.py)
2. **普通轮先查物理状态同步。** 当前一个动作分十个物理小步。此前同一软件栈的一次 50 小步剖析中，取回物理结果累计 3.61 秒，其中两项场景变化回调占 1.00 秒。NVIDIA 的 Fabric 可从实时缓冲区向场景提供位姿。下次短回放可只切这条路径，保持步长、碰撞与求解设置，核对三路画面、瓶子位姿、进度与结束步。这 5.73 分钟若降两成，每轮约省 69 秒。[本机剖析记录](DOJO_SPEED_TRIAL.md) · [Isaac Lab Fabric](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/api/lab/isaaclab.sim.html#isaaclab.sim.SimulationCfg.use_fabric) · [OmniGibson 的位姿来源](https://behavior.stanford.edu/omnigibson/under_the_hood.html#sources-of-truth-usd-physx-and-fabric)
3. **开局先区分稳定检查和相机预热。** Dojo 先跑 300 步，逐物体检查位置和朝向。随后预热 200 步，每五步生成一份完整观测，共 40 次。调用方丢弃这些返回值，相机采集本身仍会推进缓冲。可先分别计时等新帧、读回和组装，优先省去被丢弃的组装，保留稳定检查与首帧。控制和投瓶的优先级更低。当前插值仅 7.5 秒，投瓶判定共 54 秒。官方实现在同一动作后分别检查整局成功和当前瓶数阶段，可统计同一瓶被重复查询的次数，再决定是否只复用这一步的入桶结果。[Dojo 开局](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/src/eval_client/eval_env.py) · [投瓶任务](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/task/RoboDojo/tasks/put_bottles_into_dustbin.py) · [ManiSkill 按步复用判定](https://github.com/mani-skill/ManiSkill/blob/main/mani_skill/envs/tasks/tabletop/stack_cube.py)

## 复现、配置与回滚

- [分进程实现](../../tools/dojo_grpo/native_shards.py) · [训练与独评路由](../../tools/dojo_grpo/native_entry.py) · [GRPO 训练配置](../../experiments/dojo-bottle-stage-grpo/formal.yaml) · [仿真配置覆盖项](../../experiments/dojo-bottle-stage-grpo/process-scaling/native-overrides.json)
- [对照脚本、启动和回滚](../../experiments/dojo-bottle-stage-grpo/process-scaling/README.md) · [逐配置数据](DOJO_PROCESS_SCALING_DATA.json) · [训练加速总索引](ACCELERATION_INDEX.md)。将 `train_sim_processes` 改回 1 可恢复单进程采样。

[独立评估、Fabric、开局预热与投瓶判定的配对实测](DOJO_BOTTLE_FAST_EVAL.md)。
