# 单个动作步只判断一次同一瓶子

一个训练轮采 256 局。最近的 24 个普通轮，投瓶与成功判定平均花 1 分 48 秒。一局有四只瓶子，Dojo 在每个动作步会先问“全进桶了吗”，随后又问“达到下一阶段了吗”。例如前两瓶刚入桶、夹爪已张开，当前实现可能询问 13 次，实际涉及 4 只瓶子。每次都需读瓶子和桶的位姿、做投影和包含判断。

[step_cache.py](step_cache.py) 仅在一次 `RewardManager.step` 调用期间复用相同问题的答案。键包含场景、瓶子、桶、上下两个高度阈值；下一步重新读位姿。原任务继续逐步判定并按原顺序检查夹爪、双臂和阶段。配置位置是 `NativeLoop.reset` 调用 `bottle_geometry.configure` 之后。单个短测进程安装 `manager.step = cached_reward_step(manager)` 即用，原生代码和任务参数均沿用原版。

## 验证

CPU 用服务器实际安装的 `env/reward_manager/reward_manager.py` 和 `task/RoboDojo/tasks/put_bottles_into_dustbin.py` 运行 [check_cache.py](check_cache.py)。测试执行这两个文件中的真实任务注册、条件与阶段逻辑，离散输入给出瓶子进桶与否、夹爪和双臂状态。单场景比较 256 种状态下的成功、进度分和阶段，第二组用两个环境和相邻两步互换的瓶子状态检验缓存生命周期。

GPU 短测可复用此前 [16 个场景的固定动作回放](../physx/physx_native.py)。保持相同物理容量、布局 102/106 和同一份 14×50 步动作带，测试入口调用 `native_probe.replay(loop, record, cache=...)`。其中 `record` 是原有 PhysX 回放函数。两卡交叉顺序运行开/关两版，比较每卡 `reward-step-metrics.json` 中真正执行几何计算的次数、判分秒数，以及 `physx-result.json` 的动作执行墙钟。原有轨迹已记录每个动作的奖励、逐瓶入桶时刻、成败、结束步与画面，可直接逐项比对。线下枚举的 35.9% 是少做的几何计算次数，整轮收益需用真实轨迹和计时估计。

RoboDojo 的四阶段和阈值来自[任务源码](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/task/RoboDojo/tasks/put_bottles_into_dustbin.py)。ManiSkill 的叠方块环境先在 `evaluate` 判断两个方块的位置关系，随后在 `compute_dense_reward` 直接使用当步已有的结果。[ManiSkill 实现](https://maniskill.readthedocs.io/en/latest/_modules/mani_skill/envs/tasks/tabletop/stack_cube.html)
