# 一个动作的十个物理小步

丢瓶子每 40 毫秒下发一个策略动作。Dojo 在这段时间内做十次 4 毫秒的物理求解，随后检查入桶和双臂归位。正式 64 路第 32 轮，物理用 7 分 11 秒，占整轮 20 分 16 秒的 35%。同步场景只是这 7 分钟的一部分。旧版 Tracy 测到 50 次取回中有 1.04 秒用于同步；之后正式训练已关掉速度字段写回，位姿写回的净收益要重新计时。[第 31、32 轮整轮记录](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/58b9bd391540365e36010ddc42df14bf2ee05604/experiments/dojo-bottle-stage-grpo/process-scaling/dec01/width-round.json) · [Dojo 原生动作循环](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/src/eval_client/eval_env.py)

**两种运行方式。** 基准在每个小步后将物体位姿写回 USD。实验在第一个小步前关闭位置写回，第十个小步前恢复，再用原有的求解与取回过程写入最终位姿。安装版设置接口仅改显式传入的键，速度写回继续使用正式配置。开局和相机预热沿用原版。[Omni PhysX 输出机制](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/simulation_control/simulation_control.html) · [Isaac Sim 5.1 的 PhysicsContext 接口](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/py/source/extensions/isaacsim.core.api/docs/index.html)

**重点看瓶子落稳的一刻。** PhysX 提供的 active actors 列表按本次取回更新，只纳入移动过的刚体。如果位姿输出走这条路径，第 1–9 小步内落稳的瓶子在第 10 步可能已经静止。因此宜在动作末直接比较任务读出的位姿与独立物理读数，覆盖抓持、掉落、落稳和进桶，同时核对同动作回放的两条真实轨迹。已落稳的瓶子可以连续检查数个动作。任务坐标相对各环境的原点，PhysX 则给世界坐标，比较位移或对齐坐标系后再比绝对位置。[PhysX Active Actors](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/RigidBodyDynamics.html#active-actors)

本机 RigidPrim 在物理句柄有效时，可直接读取求解器的世界位姿再换算到父坐标。因此，任务位姿和物理张量一致时，还应独立从 USD 对象读取世界变换，与求解器比较。NVIDIA 文档示例使用 UsdGeom.Xformable 的 ComputeLocalToWorldTransform；此读数覆盖相机可能消费的场景状态。

**计时与行为。** 同设置同卡重复运行给出自然差异；相同布局、动作带、采样点和测量开销有助于解释开关的差别。每轮的收益再用两批 256 局、更新与存盘的时间验证。此前首帧渲染对照使用两个布局，分别在起点及固定 50 个动作后比较三路画面、同机器人状态与噪声的预测动作。这能量化观测直接影响；完整投瓶与归位可另用全长轨迹验证。[相机对照设计](../reset-prelude/README.md)
