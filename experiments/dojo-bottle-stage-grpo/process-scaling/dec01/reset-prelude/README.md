# Dojo 丢瓶子 · 开局静止渲染

当前训练开局的顺序是摆稳四瓶 → 机器人静止时连续渲染 10 次 → 继续预热相机 200 个物理步，期间同步画面 10 次 → 给 π0.5 第一份观测。这次只把静止时的前一段由 10 次改为 3 次。后面的物理步、相机交付和策略取帧照常执行。[Dojo 原生开局](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/src/eval_client/eval_env.py) · [Isaac Lab 的重置后补渲染选项](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/refs/changelog.html)

上次同版本的 8 个仿真进程分别记录了每次显式渲染及其调用位置。10 次静止渲染共用 21.27–26.08 秒，其中第 4–10 次合计 9.97–11.09 秒，中位数 10.77 秒。按平均 10.71 秒计算，四批采样一轮对应约 43 秒，两批约 21 秒。整批并发、启动时的渲染开销和首帧冷启动会改变实际节省。[逐调用历史记录](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/c3ca4dd6e8506e43efeb1014a4613dcc810024be/experiments/dojo-bottle-stage-grpo/process-scaling/settle-planner/reset-parts.json)

短测按当前正式配置选每进程 8 或 16 条轨迹。两卡共覆盖两个已知布局；同卡先后测试 10 次、3 次以及重复运行 10 次，另一张卡交换首两项顺序。相同的 50 步真实动作在三版重放，保存两组时刻（首个动作前、第 50 步后）的瓶身和垃圾桶位姿、关节状态、三路完整画面、阶段记录和结束标记。复用之前的冻结 π0.5 比较，固定布局、关节状态和噪声，单独量化图像差异引起的关节动作与夹爪动作差。10 次重复运行提供同设置的正常波动。50 步覆盖开局与第一段执行，整局成功率须另看闭环。

[配对调度](prelude_job.py) · [直接观测与固定动作回放](prelude_native.py) · [冻结策略比较](prelude_policy.py) · [原生控制流核查](check_source.py)。实测输出在试验目录的 `comparison.json`，各测臂保留 `physx-result.json` 和 `layout-*.npz`。
