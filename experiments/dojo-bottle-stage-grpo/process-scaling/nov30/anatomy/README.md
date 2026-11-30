# Dojo 丢瓶子 · 第 49 轮曲线与仿真耗时

深圳 1 机，11 月 30 日。π0.5 四阶段 GRPO，5、6 卡，每轮训练 128 局。每卡同时运行 4 个进程，每进程 8 局，采两批。正式独评用逐步渲染，在 32 个固定布局上各执行一局。[逐轮指标和分项均值](results.json) · [原始计时与逐局回执摘录](source.json)

![训练与独立评估](training-eval.png)

训练前 10 轮平均 23.0%，最近 10 轮 24.8%。第 48、49 轮各为 47/128、20/128。第 10 轮训练的常规日志缺项，由两卡四批的成功局数 15、19、2、1 补得 37/128。正式独评从原始模型到第 2、10、20、30、40 轮依次为 19、18、15、16、19、19 / 32。第 40 轮平均投入 3.59 瓶，原模型为 3.38 瓶。逐布局比较，8 局由败转胜、8 局由胜转败。第 40 轮起独评改用每卡 2×8，之前每卡一个进程建 32 个场景、计分 16 局。训练收益继续看新并发下连续几次独评。

## 逐层看一轮耗时

第 41–48 轮都是普通训练轮。每轮平均 16.76 分钟，范围 16.45–17.01 分钟，采样占 15.46 分钟。第 40 轮独评另用 14.13 分钟，每十轮摊一次约为 18.17 分钟/轮。每波取较晚完成的卡，卡内沿用仿真器记录的最慢执行分支。下表中的 GPU、进程和内层函数耗时均按墙钟口径归并。

| 一轮的工作 | 实测均值 | 里面的工作 |
|---|---:|---|
| 动作执行时的物理步进 | 358.4 秒 | 每个动作分成 10 个小步。每步提交物理求解、等待结果，也会在 CPU 上通知场景物体已经移动。外层写控制和刷新状态另计 11.0 秒。 |
| 每批重置场景 | 229.8 秒 | 重载布局和机器人，通用任务先跑 300 步。恢复桌面、物体位姿时分别跑 20 步，再跑 300 步检查稳定性。最后预热相机 200 步，每 5 步取一次观测。八轮 128 次分进程重置都首试通过。 |
| 每批启动仿真服务 | 84.6 秒 | 两批各约 42 秒，包含载入 Isaac、创建任务、预热运动规划器和等服务就绪。本次收到的一份启动日志中，Isaac 报启动完成时为 17.4 秒。 |
| 控制和任务判定 | 149.3 秒 | 关节插值 7.8 秒，下发控制等其他动作处理 78.5 秒，投瓶进度和成功判断 63.0 秒。 |
| 训练取图、模型推理、参数更新 | 82.1 秒 | 分别是 19.2、21.7、41.3 秒。权重同步另用 5.4 秒。 |
| 其余 | 84.8 秒 | 含进程间传递、同步空隙、存盘与轮末工作。单独读取第 49 轮检查点目录创建时间与写完标记，相隔约 28 秒，起始时间分辨率为 1 秒。它来自另一轮，未从八轮均值重复扣除。 |

## 三个最值得验证的切口

1. **先试关掉运动规划器预热。** 本次策略已经输出关节目标。启动栈显示，环境构造时却在让 cuRobo 预热逆运动学和轨迹优化，之后才收到重置请求。原生 `need_planner` 正好控制这一步。省时的来源是每轮 84.6 秒启动时间中的一部分。适合单独对照开关，保持布局、输入动作和模型噪声相同，核对启动墙钟、首帧、机器人与瓶子姿态、下一块动作和逐瓶入桶步数。[原生开关](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/robot_manager/robot_manager.py) · [独立 Dojo 关节控制接入](https://github.com/worv-ai/vla-evaluation-harness-public/blob/main/docs/reproductions/robodojo.md#integration-findings-validated-empirically)

2. **物理里先查“场景树”这一项。** 之前固定动作回放的 50 个小步中，取回物理结果连同回调用了 3.61 秒。场景树处理变化用 0.47 秒，另一个 USD 属性缓存回调用 0.53 秒。前者维护界面里显示物体名称和层次的树。正式仿真进程的日志也确认加载了 `omni.kit.widget.stage` 与 `omni.kit.window.stage`。可先用 Tracy 找出正式 4×8 下该扩展的耗时，再用精简的无界面配置单独测试移除该项，保留三路相机与原物理同步；两类回调分别计时。RLinf 在 BEHAVIOR 做过精简显示通路，NVIDIA 也区分界面扩展、显示视口和传感器。关闭视口能否消除场景树回调，须由实测判断。本机先前用 Fabric 整体换同步通路虽快，同一串动作下任务读到的瓶子位置最多相差 15.5 厘米。[NVIDIA 扩展说明](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/python_scripting/manual_standalone_python.html) · [Tracy 剖析指南](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/utilities/debugging/profiling_performance.html) · [RLinf 的系统优化实录](https://rlinf.readthedocs.io/en/release-v0.4/rst_source/resources/blog/behavior_system_optimization.html)

3. **开局优先测稳定性检查中读取位姿的成本。** 从通用任务到评估任务，可数到 300 + 20 + 20 + 300 + 200 = 840 次循环内的仿真步进，另有重载等零散步进。各段分别承担场景准备、摆放物体、检查静置和相机预热。稳定检查每步按场景、物体逐个取位置和朝向，张量逐次传回 CPU。可在同一物理时刻把 8 个场景的位姿成批读取，对照原实现每步的相对坐标、四元数、稳定判定和录取布局。开局照常执行原来的物理步数。此前 40 次观测组装合计约 0.3 秒，等相机出帧约 14.6 秒，都是单次重置短测的值。[Dojo 通用重置](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/environment/task_env.py) · [恢复布局位姿](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/scene_manager/scene_manager.py) · [稳定检查](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/scene_manager/layout_manager.py) · [Isaac Lab 刚体视图](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab/isaaclab/assets/rigid_object/rigid_object_data.py)

控制侧另有一个具体切口。官方控制队列补缺失项、更新上次控制值时会分别调用 `get_action`；夹爪限速会按环境取当前关节值。取一个环境的数据也会先克隆一批关节张量。可以在同一物理时刻共用一次状态读取，并逐场景核对最终发给机器人的关节和夹爪目标。已有 RoboScope-Kit 的补丁覆盖关节插值。本站插值全段只占 7.8 秒，控制队列的重复读数尚未单独计时。[Dojo 控制队列](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/robot_manager/control_manager.py) · [RoboScope-Kit 的具体补丁](https://github.com/MINT-SJTU/RoboScope-Kit/blob/30158a77ae222701f5c31c327ebdc5085281b6fa/benchmarks/robodojo/patches/control-state.patch)

本次使用运行日志、逐局回执、检查点时间和已安装源码，正式训练保持原设置。复算运行 `python rounds.py source.json results.json`，绘图运行 `python figure.py results.json 输出目录`。绘图使用 ReportLab、pypdfium2 和 Pillow，可用 `--font` 与 `--bold-font` 指定中文字体。
