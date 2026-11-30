# Dojo 丢瓶子 · 正式训练与开局稳定检查

本实验使用 RoboDojo 的 `put_bottles_into_dustbin`、π0.5 四阶段 GRPO、每轮 128 局。训练每卡 4 个仿真进程，每个带 8 局，分两批采样。32 局独评每卡 2 个进程，各带 8 局。训练按动作块渲染，独评沿用逐步渲染。

## 已应用的加速

关节控制策略直接下发目标关节角度。两条机械臂通过 Dojo 原生 `need_planner=false` 跳过 cuRobo 路径规划器初始化。训练器和优化器连续运行，下一批新建的仿真进程即使用该设置。第 58 轮两卡共八个分进程都报告零个规划器，完成了参数更新和检查点保存，训练成功 30/128。恢复原设置可把本实验的 `need_planner` 改回 `true`，同样在下一批生效。[运行配置](../native-overrides.json) · [运行入口](../../../../tools/dojo_grpo/native_entry.py) · [独立开关验证与三路画面](../planner-stage/README.md)

第 55–57 轮两批仿真启动合计平均 89.0 秒，第 58 轮为 44.2 秒，节省 44.8 秒。取两卡中每批较晚结束的一路，每个 GPU 进程的耗时只计一次。第 57→58 轮的完整检查点间隔为 16 分 9 秒；成功结束的早晚、物理工作量和存盘也随轮次变化。[两批原始计时与完整轮次](round58.json) · [逐轮分项](rounds.json)

## 300 步是在等什么

先将场景和机器人推进 300 步，再恢复桌面和物体位置，各缓冲 20 步。此后才是专门用于验收布局的 300 步。它逐步检查每瓶相对于开头的滑移、旋转和桌面高度；最后 100 步再检查相对这段开头的姿态，允许角度从 30° 收紧到 10°，逐轴位置阈值是 4 厘米，最低高度为桌面下 5 厘米。随后还有 200 步相机预热，期间每 5 步等新帧并取三路观测。它们发生在策略执行第一步之前。[通用重置](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/environment/task_env.py) · [摆放桌面和物体](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/scene_manager/scene_manager.py) · [稳定判定](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/scene_manager/layout_manager.py) · [评估环境](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/src/eval_client/eval_env.py)

出现不稳定时，Dojo 标记对应场景；本实验会用备用布局重置。训练中同一个布局的八局一起换，独评一次换一局。该次开局不计入策略失败；连续无法建立有效场景时仿真进程才报错。这里使用官方保存的布局，训练和独评分开抽取。截至第 58 轮，训练分进程有 949 次完成重置检查，覆盖 95 个曾请求的训练布局，记录中 0 次触发换布局；固定独评记录中 18 次检查、0 次触发。次数是分进程的重置尝试，包括重复布局。[布局分组与替换](../../../../rlinf/envs/robodojo/protocol.py)

## 对照口径

同一批 32 个固定布局分别跑官方 300 步、150 步、完全跳过该检查，以及官方 300 步的独立复跑。150 步版保留最后 100 步的严格判定；零步版保留已存在的布局有效标记。四版都照常执行通用重置、摆放缓冲和 200 步相机预热。两卡各跑全部布局，互换固定动作和闭环执行的两半。固定动作检查四个瓶子的位姿、入桶时刻、结束步和三路图像；固定状态和模型噪声替换图像，检查传给关节的动作。闭环执行另看原 π0.5 的完整任务表现，官方复跑给出自然波动的参照。

其他项目也会等物体落稳。OpenVLA 在 LIBERO 开局执行 10 个空控制动作；控制步和 Dojo 的物理小步长度不同。Habitat 在生成重排场景时完成落稳仿真和位移验收。ManiSkill 的 PickClutterYCB 从已准备的场景直接批量恢复初始姿态。这几种做法支持按任务测量等待和预计算开局的价值。[OpenVLA 评估](https://github.com/openvla/openvla/blob/main/experiments/robot/libero/run_libero_eval.py) · [Habitat 布局生成](https://github.com/facebookresearch/habitat-lab/blob/main/habitat-lab/habitat/datasets/rearrange/rearrange_generator.py) · [ManiSkill 重置](https://maniskill.readthedocs.io/en/latest/_modules/mani_skill/envs/tasks/tabletop/pick_clutter_ycb.html)

