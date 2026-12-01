# 丢瓶子训练 · 一个动作需要写几次位姿？

每个机器人动作持续 40 毫秒。PhysX 分十次求解运动和碰撞，每次 4 毫秒。现在十次都把新位置写进 USD 场景，正式训练已经关掉速度字段写回。候选改动是前九次只更新物理和控制状态，第十次把最新位姿交给场景，再照常判分。此前一次 50 个小步的 Tracy 采样中，取回结果用 1.38 秒，其中 1.04 秒用于同步位姿。该采样早于关闭速度写回，当前能省多少秒需要重测。[Dojo 动作循环](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/src/eval_client/eval_env.py) · [既有剖析](../baseline-review/physics.md)

| 谁在读 | 已核对的行为 |
|---|---|
| 双臂和夹爪 | 每个小步仍下发关节目标。夹爪读 Isaac Lab 的关节张量；可选的末端异常检查读连杆姿态张量。两处都应继续读当前小步。原生启动器按任务的 `Articulation` 段决定是否开该检查，丢瓶的官方配置只有刚体与几何体。 |
| 任务判分、相机 | 十个小步结束才调用 `reward_manager.step`，训练在模型查询等取图点调用相机。中间物理调用传入 `render=False`。开局稳定检查和相机预热另走重置流程，需要照常更新场景。 |
| Isaac Lab 和扩展 | 每个小步都保留控制写入、物理求解和 `scene.update`。框架还能调用已配置的 interval 事件。现有本地快照未枚举运行中所有扩展订阅者，尚待确认有无插件在动作中途读 USD。 |

[官方任务配置](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/task/RoboDojo/config/put_bottles_into_dustbin.yml) · [Dojo 机器人控制](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/robot_manager/robot_manager.py) · [Dojo 物理小步](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/environment/isaac/direct_rl_env.py)

**最短验证路径。** 安装版 `PhysicsContext.set_physx_update_transformations_settings(update_to_usd=…)` 控制位置写回，和速度开关独立。首选保留十次原生 `sim.step`，前九步关闭位置写回，第十步进入物理前打开，让原有 `fetch_results` 完成写回，然后判分。这样两个开关操作集中在动作边界；开局、异常退出及独评均用原设置。另有显式接口 `get_physx_interface().update_transformations(False, True, False)`，只提交刚算完的位姿，本身没有时间步。官方示例将推进和提交分开。显式提交在本机关闭自动写回后能否补齐中途休眠的物体，还需验证。原生每步已执行阻塞式 `fetch_results`，无需为上述测试额外推进物理；提交本身的复制与等待计入净耗时。[NVIDIA 原生接口](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physx/docs/api/python.html#omni.physx.bindings._physx.PhysX.update_transformations) · [NVIDIA 使用示例](https://forums.developer.nvidia.com/t/speed-up-the-simulation-without-affecting-the-physics/164502)

短测先回放同一段包含抓持、掉落和落稳的动作。逐动作核对判分前的任务位姿与 PhysX 位姿、控制目标、入桶时刻和总小步数，再对照三路画面、同噪声模型动作和批次墙钟。此前单独切到 Fabric 后，同动作回放有一瓶在第 200 步相差 15.5 厘米，但在开启 Fabric 的额外检查里，任务接口与 PhysX 的 40 个位移读数吻合。这次应同时查“同一次运行两个接口是否一致”和“两次回放实际轨迹是否一致”。[此前 Fabric 对照](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/dojo-bottle-stage-grpo-20261129/docs/performance/DOJO_BOTTLE_FAST_EVAL.md)
