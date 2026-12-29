# X186 训练增量的重放、补拍与标签核对

[五题分组](recoverwide.md) · [逐景表](recoverwide.csv) · [185 采集入口](../recovery185/capture.py) · [前三景验收](xremedy186_pack.md)

## 这次怎样沿用 185

1. 对照失败前缀，找同景通过的示范。使用 185 的物理仿真、事件表、关节过渡和任务判分。历史 π 直接给关节目标，X 原生则逐步调用末端规划器，须把两臂每次请求与实际规划子步一并保存。重算轨迹偏离原生状态时，按 `recaptured` 或 `alternate_ik` 另记。
2. 选最晚可操作的接管点，尝试处理已观察到的问题；救不回则回到闭爪前、接近或运动转折。每个初景只保留一条稳定轨迹，优先原生前缀和已验收的教师。通过状态与静置复播后才进入三机位补拍。
3. 相机采用 185 恢复集的 32 SPP、三机位、相同标定和逐控制步拍摄。182 早期采集曾使用 8 SPP，切换会改变输入图像，故本次不降采样。相邻任务复用渲染实例、优先安排长轨、CPU 并行读回、前三条验收包的图像硬链接复用。24 路持续工作，每卡 12 路，教师按完成轨迹提前提取。
4. 训练只取接管之后的状态动作对。首次闭爪前给出的纠正也要保留完整观察，便于后续从同一初景实测。28 条执行器替换成功的轨迹用首次闭爪前 19 步作训练起点，它们没有教师接管。按 185 式恢复类别给训练，前缀来源保留供单独审查。

## 两条需要特别处理的轨迹

- 双罐 184，单纯换控制器只在触发瞬间成功，静置未过。保留数值逆解前 35 步，在 18 步内渐变到同景 π-GAR 180k 反应式动作，224 步通过且静置通过。
- 提篮 8，原始替换控制的最高抬升接近 80 cm、相邻关节最大变化 2.09 rad。同景教师修复了关节跳变，高度仍接近 79 cm。保留本景前 62 步抓取，用 8 步过渡到 41 号的第 66 步搬运位置，最高抬升 25.81 cm，相邻关节最大变化 0.171 rad，334 步通过且稳定重播。0.60 m 与 0.73 rad 只用于离线挑出极端动作，单看高度会误判正常的高路线。

## 怎样正确回放

|字段|含义|
|---|---|
|`q.npy`|每步写入的双臂目标及夹爪，共 n+1 行。本次使用 q[t] 生成当前状态，q[t+1] 仅作为原口径对照|
|`execution.npz/robot`|真实双臂关节与左右 TCP，26 维|
|`execution.npz/w, after`|物体中心、双手 TCP 和静置后状态。抽屉第二个对象为柜体功能点|
|`execution.npz/ee, suffix`|原生前缀 16 维末端请求，后接 14 维关节命令。数值逆解分支的 ee 为空，suffix 为全部关节命令|
|`plans.npz`|仅混合分支使用，按物理步与左右手存放请求、状态、位置和速度子步|
|`execution.npz/act`|统一 n×14 表。混合分支的前 cut 行由已记录的下一步目标占位，不能作为原生动作回放。从 cut 开始与真实后缀一致，用作训练标签|
|`rgb.zst, offsets.npy, views.npy`|压缩图像、每帧偏移与逐帧摘要。内参与逐步外参在 execution.npz|

混合分支必须先按 `plans` 和 `ee` 执行，再走 `suffix`。两端都由 [replay](xremedy186_pack.py) 统一测量。严格模式要求在记录的最后一步由任务自身设置 `eval_success`，再静置 200 个物理小步调用 `check_success()`。每帧核对命令、实测机器人和世界状态，静置后再核对一次。摄像机拍在动作之前。16 条混合分支共享此协议，其他 108 条全程以关节命令复现。

若 `teacher` 记录的是数值，要结合 `branch` 使用。11 条 `direct/... + axis` 的 0.55 是手间位移分担比例，`scan/4-537` 的 26 则是教师示范编号。

## 状态动作与时间

同一条 n 步轨迹有 n 组三机位图像和 n+1 行 q。对于每个 cut ≤ t < n，取当前画面、q[t] 以及 act[t] 至 act[min(t+159,n−1)]。用 [xdata.FK](xdata.py) 将关节转换为原生 X 的 EE 点，再按 [xmodel.encode](xmodel.py) 生成 20 维表示。TCP 在 EE 局部 X 轴正向 12 cm，转换只做一次。让训练器按原有有效长度掩码处理尾部。

2026-12-29 的 [同景对照](recoverwide_labels.md) 之后，本次新增 124 条选用实发命令，旧池 2,799 条保持原口径。早期三条复用的 xlabels.npz 和首份 checks 读回的是 q[t+1]，保留用于对照；训练与正式读回从原始 execution.npz 独立取值。观测和教师图像时刻不变。

新增 22,226 个起点中，0、40、80、120、160 帧分别有 22,226、17,651、13,199、8,819、4,981 个真实图像目标。扫码 11 条精修只留 2–11 步，共 55 个起点，保留当前帧，未来目标不可用。不能把填充动作末端当成新图像。

## 复核入口

在原有机器人项目和 185 依赖环境下，沿用 X186 专属目录。采集目录为 `handoff182/recoverwide`。以下按数据流列出代码，镜头程序仅在已分配的双卡空档执行。

|环节|源码与收据|
|---|---|
|前三条复用，按初景去重|[recoverwide.py](recoverwide.py) 生成 seed.json|
|独立 CPU 逐景重建|[recoverwide_cpu.py](recoverwide_cpu.py) 生成 qualified.json 和冻结的 frozen.json|
|仅用可见前缀查异常和接管时机|[recoverwide_signals.py](recoverwide_signals.py)、[recoverwide_prefix.py](recoverwide_prefix.py)|
|依次等调度让卡、补拍|[交接入口](recoverwide_wait.py) 仅限本次已授权的 4,000 步交接，[采集器](recoverwide_gpu.py) 输出逐轨 pass.json、进行中 partial.json、完成后 pool.json|
|图像、事件、控制与标签读回|[recoverwide_check.py](recoverwide_check.py) 用部署的 X 图像读取器逐个起点读取并核对 160 步标签，完成后输出 verified_issued.json|
|独立 CPU 执行差异|[recoverwide_control.py](recoverwide_control.py)、[recoverwide_transfer.py](recoverwide_transfer.py)|
|扫码、交接在两组底稿上的控制对照|[扫码初测](recoverwide_axis.py)、[扫码复测](recoverwide_axis_near.py)、[交接](recoverwide_handoff.py)，方法和PID见[函数对照](recoverwide_effects.md)|
|取值时间和 X 编解码物理配对|[状态/动作](recoverwide_action.py)、[时刻核对](recoverwide_timing.py)、[已发目标](recoverwide_issued.py)、[末步隔离](recoverwide_terminal.py)，见[动作标签核对](recoverwide_labels.md)|
|本地复核|用轻量收据运行 [recoverwide_summary.py](recoverwide_summary.py) 重建逐景表|

前三条保持固定顺序，提篮 8 放最后。按 `key` 对齐新增图像和特征，不使用临时 partial.json 中的位置作为最终索引。若重启，已有通过收据和控制摘要一致的轨迹沿用，待完成项以 frozen.json 为准。
