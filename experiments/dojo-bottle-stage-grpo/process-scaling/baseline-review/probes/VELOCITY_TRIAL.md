# Dojo · 单测速度写回

物理引擎始终计算速度。本试验只比较要不要把每步速度再写一份给 USD 场景。两组均保留位置写回、三路相机、碰撞求解、控制频率、既有四进程分工和相同的开局。开局都按原版完成，比较范围从模型拿到第一张图之后开始。[NVIDIA 对应版本说明](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/ux/source/omni.physx.ui/docs/dev_guide/sim_management.html#update)

1. 将 `velocity_slot.py`、`velocity_pair.py`、`velocity_probe.py` 放在原线程试验目录。用以下命令准备测试、排队及查看进度。

   ```bash
   python dojo-thread-study56/velocity_slot.py stage
   python dojo-thread-study56/velocity_slot.py arm
   python dojo-thread-study56/velocity_slot.py status
   ```

2. 5、6 卡原有检查点交接器按两项中较晚的一项安排测试：当前完整检查点之后一轮，或者控制补丁试验预定检查点之后一轮。例如控制在第 66 轮切卡，则速度测试最早在第 67 轮切卡。每卡两次运行，5 卡原版在前，6 卡原版在后。复用原有卡绑定、回放动作、布局、模型噪声、异常退出清理和交还卡逻辑。

3. 用原模型环境的 Python 汇总，两卡应各有四份工作进程的生效回执。

   ```bash
   python dojo-velocity-pair56/velocity_pair.py results dojo-velocity-pair56
   ```

原始实配记录中位置和速度写回均为开。试验在重置后先读回两者，调用 `env.physics_context.set_physx_update_transformations_settings(update_velocities_to_usd=...)`，在第一个动作物理小步前和后续动作块再次读取。每个试验进程退出即恢复原启动配置。

速度看两卡整批与执行段墙钟、固定回放分片的物理步进。行为看 32 局固定动作下四瓶姿态、逐瓶入桶时刻、成功与结束步。第 50、150 个动作后比较仍在运行的相同布局，核对三路图、机器人状态和固定噪声下 π0.5 给出的动作。另有 32 局模型闭环成绩。运行前可在相同模型历史复跑中核对画面与动作的正常波动；首帧来自共同的原生初始化。
