# Dojo 丢瓶子 · 规划器加速与开局验稳

**正式训练已关闭 cuRobo 路径规划器，保留官方的 300 步验稳。** π0.5 直接下发关节角，仿真启动可以跳过路径规划器。第 55–57 轮，每轮两批仿真启动平均 89.0 秒；第 58、59 轮分别为 44.2、40.1 秒。两卡共八个仿真进程均报告零个规划器，训练完成 128 局并写入第 58 轮检查点。回滚只需把该实验的 `need_planner` 改回 `true`，下批仿真生效。[配置](../native-overrides.json) · [实现](../../../../tools/dojo_grpo/native_entry.py) · [规划器开关与三相机对照](../planner-stage/README.md)

短测结束后，两卡按上述正式配置从第 58 轮续训。第 59 轮共 26/128 成功，已完成参数更新和存盘。自这轮首批仿真启动至完整检查点为 16 分 01 秒。最近一次独评是第 50 轮 21/32。[恢复记录和两批启动计时](recovery.json)

任务为 `put_bottles_into_dustbin`，使用 π0.5 四阶段 GRPO。每轮 128 局，5、6 卡各用四个仿真进程，每进程八局，采两批。独评固定 32 个布局，每卡两个进程，各八局。训练按动作块渲染，独评逐步渲染。

## 300 步有什么用

开局时先推进场景和机器人 300 步，再摆回桌面和物体，各缓冲 20 步。**本次改的是接下来专门检查四只瓶子的 300 步**，其后仍有 200 步相机预热。每个物理小步 4 毫秒，验稳覆盖仿真世界里的 1.2 秒。每一步都读瓶子的位姿。相对起点单轴滑移超过 4 厘米、旋转超过 30°，或位置低于桌面 5 厘米，就标记这个开局无效。最后 100 步另与该窗口的开头比较，旋转上限收紧到 10°。[Dojo 重置流程](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/src/eval_client/eval_env.py#L224-L252) · [官方验稳条件](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/scene_manager/layout_manager.py#L580-L679)

发现无效开局，适配器用备用布局重摆，再开局。训练时同一布局的八条轨迹一起替换，下次独立训练请求仍可抽到这个布局。独评只替换对应一局。当前每个分进程有两次开局机会，策略从有效开局开始计分。旧设置跑到第 58 轮，训练 949 次分进程检查覆盖 95 个布局，独评 18 次检查覆盖 32 个布局，两者均未触发替换。此前四版丢瓶子合计 900 次训练重置也全部通过。倒液体的一条旧训练在 102 次重置中有 2 次记录了无效槽位。[抽样与替换实现](../../../../rlinf/envs/robodojo/protocol.py) · [第 58 轮检查记录](reset-history-58.json) · [历史计数](rounds.json)

在 32 个固定布局上对照。两卡互换固定动作回放和模型自主执行的布局，两种测法各覆盖 32 局。四组使用相同的冻结 π0.5、噪声和 700 步预算。

| 开局设置 | 回放相同动作 | 模型自己看图操作 | 直接观察 |
|---|---:|---:|---|
| 官方 300 步 | 17/32 | 14/32 | 全部布局通过。 |
| 官方 300 步复跑 | 17/32 | 13/32 | 回放的 32 局，逐瓶入桶时刻和结束步完全相同。 |
| 缩至 150 步 | 未开跑 | 未开跑 | 两卡都先筛掉布局 17，换备用布局再试，该分进程仍有布局未通过，两次重置用完。 |
| 跳过这 300 步 | 8/32 | 15/32 | 回放中 9 局由胜转败。模型自主执行则有 7 局由败转胜、6 局由胜转败。 |

**150 步为什么反而拦下了布局？** 保留最后 100 步的严格检查使其从第 201 步提前到第 51 步。布局 17 的一只瓶子在第 72 步相对窗口起点转了 10.23°，超过 10°。原版同批在第 150 到 300 步间仍出现了最大 5.29 毫米、11.45° 的变化。试着在零步版后续的相机预热中旁路计算相同的位移与角度条件，32 个布局也有 1 个触发。[重置与替换](admission.json) · [实测位姿和阈值](reset-parts.json)

**跳过等待怎样影响动作？** 布局 6 前三瓶均在第 41、96、342 个动作步进桶。用完全相同的动作，原版在第 581 步投进第四瓶，跳过等待则在 700 步结束时仍只有三瓶。对所有布局，首帧时瓶子的位置差中位数为 0.002 毫米，固定动作执行 300 步后达 8.60 毫米。原版复跑在这两个时刻均为零。固定输入的机器人状态和模型噪声，仅替换三路首帧，预测关节动作差中位数为 0.18°，原版复跑为 0.15°。主要差异出现在后续物理交互。[三路首帧](first-frames.png) · [分步位姿](pose-by-query.json) · [逐局原始记录](paired-episodes.json)

去掉 300 步，两卡单批重置分别从 115.5→107.4 秒、116.5→107.7 秒。两卡同时工作，每轮两批，共省约 17 秒。6 卡零步版另有约 2.3 秒旁路采样，用于观察相机预热时的瓶子。原版八局进程的验稳耗时中位数约 8.55 秒，其中 5.08 秒推进物理，余下约 3.47 秒包含读位姿和判定。单独优化读取、同时保留物理，按两批折算整轮最多约 7 秒。正式训练保留当前接触条件。[成败、画面、动作及分项时间](comparison.json)

## 一轮时间与下一步

第 58 轮执行了 83,529 个机器人动作，距上轮完整检查点 16 分 09 秒。每批按较晚完成的一卡计时。[第 58 轮原始计时](round58.json) · [逐轮对照](rounds.json)

| 一轮工作 | 用时 | 实际内容 |
|---|---:|---|
| 物理仿真 | 6 分 13 秒 | 其中 6 分 02 秒在步进函数内，包含求解、取回结果和场景通知。 |
| 重置准备 | 3 分 49 秒 | 每批约 115 秒。每批约 60 秒在等相机交付画面，约 8–9 秒在验稳。 |
| 执行控制和判分 | 2 分 36 秒 | 下发关节与夹爪动作 88 秒，判断瓶子、双臂归位等 68 秒。 |
| 启动两批仿真 | 44 秒 | 已关闭路径规划器。 |
| 采样中渲染取图 | 19 秒 | 开局取图已算入重置。 |
| 推理、更新、存盘等 | 2 分 29 秒 | 此处是当轮余量。此前三个普通轮，参数更新平均 40 秒，模型推理约 22 秒。 |

1. **相机预热最适合先试。** 开局 200 物理步里，三路相机同步交付新帧 40 次，策略第一次取图时又同步一次。拼装观测仅占约 0.5 秒。建议保留所有物理步和模型取第一帧的同步，将中间等待由 40 次减到 10 次。按每次约 1.4 秒、每轮两批估算可省约 84 秒。该收益待实测，首帧、同噪声动作和固定动作回放都应继续对照。Isaac Lab 也将重置后的额外渲染次数做成参数。[Dojo 相机同步](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/camera_manager/capture/render_sync.py) · [Isaac Lab 参数](https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.envs.html)
2. **物理耗时最大。** 先在相同动作上用 Tracy 区分 GPU 求解与取回结果时的 CPU 开销。两者可能重叠。此前关场景树在两卡的加速方向不同，改用 Fabric 则出现了瓶子位姿偏差。[NVIDIA 实测指南](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/utilities/debugging/profiling_performance.html) · [Fabric 对照](../../../../docs/performance/DOJO_BOTTLE_FAST_EVAL.md)
3. **瓶子和夹爪读数可复用。** 八次短测里，一次整理 32 只瓶子的位姿，耗时中位数 9.78→8.83 毫秒，坐标和四元数逐值一致，底层仍是逐瓶读取。夹爪先按当前开度限速，随后记录这条命令，两处可以共用同一次开度读数，下一动作步重新读取。两只夹爪每条命令由 4 读降到 2 读。16/16 条的下发目标和记录相同，这两处处理平均 0.24→0.14 毫秒。两者都是局部收益。[夹爪直接对照](gripper-shadow.json) · [Dojo 控制代码](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/robot_manager/control_manager.py)

其他项目也主动处理开局物体静置。OpenVLA 在 LIBERO 执行 10 个空控制动作；Ravens 根据物体速度决定何时结束等待；Habitat 在生成场景时就筛掉落稳后位移过大的物体；ManiSkill 的堆物任务能从预先生成的姿态恢复。不同任务的控制步、接触和渲染不同，下一种值得在 Dojo 对照的设计是记录物体何时停止运动，再决定最短等待。[OpenVLA](https://github.com/openvla/openvla/blob/main/experiments/robot/libero/run_libero_eval.py) · [Ravens](https://github.com/google-research/ravens/blob/master/ravens/environments/environment.py#L204-L226) · [Habitat](https://github.com/facebookresearch/habitat-lab/blob/main/habitat-lab/habitat/datasets/rearrange/rearrange_generator.py) · [ManiSkill](https://maniskill.readthedocs.io/en/latest/_modules/mani_skill/envs/tasks/tabletop/pick_clutter_ycb.html)

## 复核

在本目录运行 `python summarize.py .` 可用逐局记录核对成功局数和入桶时刻，`python camera_figure.py .` 可用随附原图重画首帧对照。运行 `python prepare_test.py --entry <训练用 native_entry.py> --shared ../planner-stage --dest <测试目录>` 可从本次训练入口和此前的采样程序准备相同测试。

