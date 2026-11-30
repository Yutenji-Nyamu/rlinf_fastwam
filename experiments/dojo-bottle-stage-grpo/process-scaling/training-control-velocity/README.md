# Dojo 丢瓶子 256 局训练的物理与控制加速

每轮四批，每批双卡同时采 64 局。每张卡把 32 局分给四个仿真进程，独立评估每卡两个进程、各八局。两个优化都作用于训练采样的原生仿真进程。模型推理、GRPO 更新、动作步数和投瓶判定沿用原设置。

| 优化 | 一批的双卡墙钟 | 已完成的直接对照 |
|---|---:|---|
| 复用关节状态和同一时刻的控制命令 | 404.7 → 387.3 秒，省 4.3% | 5,236 个下发目标一致。32 局固定动作的各瓶入桶时刻和整局结果一致 |
| 物理仍计算速度，跳过速度字段向 USD 场景的写回 | 408.6 → 363.3 秒，省 11.1% | 620 次位姿抽样一致。固定动作 32 局逐瓶、结束步和成败一致。固定状态与噪声下预测关节动作的 RMS 差约 0.63°–2.25°；模型完整执行 11/32 → 12/32 |

两项分别做了双卡交换开关顺序的对照。各自的百分比来自独立试验。组合使用时，以正式运行的整批和整轮墙钟计算净收益。独立评估保留原生控制和速度写回，方便与前面已经评过的模型比较。[控制对照](../baseline-review/control-paired.json) · [速度对照](../baseline-review/velocity-paired.json)

## 接入和回滚

- 控制优化直接使用已测版本的 `RobotManager.get_joint`、`get_end_effector_real_val`、`control_robot`。为同一次下发复用已经展开的目标，在 CPU 关节张量上只拷贝需要的关节。下一次调用重新读取当前状态。三个方法绑定到该训练进程的机器人管理器。[RoboScope 原补丁](https://github.com/MINT-SJTU/RoboScope-Kit/blob/30158a77ae222701f5c31c327ebdc5085281b6fa/benchmarks/robodojo/patches/control-state.patch)
- 原生 `reset` 先完成场景布局、落稳和相机预热。在第一段训练动作之前，调用 `set_physx_update_transformations_settings(update_velocities_to_usd=False)`。位置仍写回，物理求解器继续计算速度。[NVIDIA 场景写回开关](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/ux/source/omni.physx.ui/docs/dev_guide/sim_management.html)
- 从当前任务保存一份原始 `native_entry.py`，在一份本地 `robot_manager.py` 副本上应用上述固定提交的补丁。运行 `python prepare_native.py <native_entry.py> <patched_robot_manager.py> <staging_dir>` 生成训练入口和两个辅助文件。先放辅助文件，再原子替换入口；下一批新建的仿真进程自然加载新设置。正式恢复时，把原入口放回同一位置即可在下一批回滚。[准备脚本](prepare_native.py) · [训练端实现](train_native_fast.py)
- 每个训练分片在首个动作前写一条本次 PID 的 `fast-native-active.json`，记录实际控制方法、位置和速度写回状态。两项均生效的读数为 `control_state_reuse=true`、`update_pose=true`、`update_velocity=false`。
