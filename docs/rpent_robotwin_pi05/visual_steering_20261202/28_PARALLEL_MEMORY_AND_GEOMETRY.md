# 并发与仿真几何：本轮实证

## 为什么以前32环境，现在16环境

旧RoboTwin/π0.5评估每卡一个进程管理多个环境；旧容量表B32约46.72GiB、B48约65.13GiB，见工作区docs/pi05-attn-20261010/CAPACITY.md与docs/u_policy_switch/06_PAIRED_EVAL_PLAN.md。现在RPent每环境独立进程，渲染/CUDA状态重复；同时每动作保存三路训练图，agent只在monitor触发时介入。两者都采用模型合批，但模拟器组织不同。

本轮发现每个环境启动即为左右手各构造并预热cuRobo MotionGen及batch MotionGen。VLA走原QPOS动作和NumPy夹爪插值，不需要这些规划器。恢复的几何原语需要它，因此采用进程内按需初始化，首次规划仍使用原构造函数/求解器，未改安装包。

| 项目 | 测量 |
|---|---:|
| 一份常驻策略 | 8548 MiB |
| 原成熟环境 | 约6562 MiB |
| 按需规划器、纯QPOS环境 | 4176 MiB |
| 自然16/卡容量估算 | 75364 MiB，约73.6GiB |
| 恢复10/卡容量估算 | 74168 MiB，约72.4GiB |
| 13:10实际自然16/卡 | 76077/75572 MiB，GPU84%/100% |

因此直接由实测容量选16/10，不再每次只加两个。旧coordinator排空正在执行的回合后，由原owner重启；第一次16环境已实际满载。恢复10是最大并发配置，活跃数取决于当任务失败数和程序生成阶段。

每任务64次是当前调度单元，已有回合直接跳过；该任务剩余回合收尾时，实际活跃环境会少于32。14:03两卡各16环境、显存77108/71834MiB；14:17该批剩6卡9环境、5卡仅常驻模型。不能把满载时测量当成任何时刻都在满载。

验证：同保留成功seed的三路初图MAE均0；重放20动作状态最大差0；QPOS前后规划器均未初始化；首次原左臂规划器调用Success，右臂保持未初始化。实现inference/lazy_curobo.py，回执public/lazy-curobo-probe-1205.json。

## 显存之外还有什么限制

并发环境、一次策略推理batch、SFT global batch是三个不同的数。当前模型服务最大合批64，但就绪观测到达多少就处理多少，不等待凑满64。GPU活跃主要还包含渲染，不能把活跃率当π0.5利用率。

16环境下近期逐动作取图约0.88–1.15秒、物理执行约0.04–0.05秒、写盘约0.002秒；含录像等的50步窗口约2.4–2.64秒/动作。训练前图和录像后图存在重复取图：同一chunk中，上一步动作后图可直接给下一步作为动作前图。独立进程重放同20动作，耗时34.635→14.836秒，三路图像MAE和状态/动作最大差均0，已为新环境启用。所有逐动作训练图仍保留；实际回执public/capture-rgb-reuse-1205.json。

新增功能点记录曾遇到原Actor.get_point的整数矩阵原位乘浮点scale异常。已用浮点副本执行相同变换，不修改资产配置；整数矩阵CPU回归与真实handover_block一步记录通过。该错误导致的0动作回合单独归档并补采，已有成功轨迹保持。

长任务墙钟预算也必须覆盖原动作上限。原统一1200秒在800动作任务上可能先超时；16环境时按实测慢窗口给`max(1200, 3×原动作上限+300)`秒，外层收尾另180秒。动作步数、任务成功判定和种子不改。单环境故障仍独立重试/记录，不拖垮整批。

## 标点为什么还需要模型

标注包括两件事：判断哪段动作在做什么；取得那段动作对应的坐标。模型擅长第一件，几何API适合第二件。

- 抓持事件：已核夹爪事件的实录TCP，程序投影。
- 空中举起/交接/开门终点：模型选择实际结束帧，程序投影该帧TCP。
- 盘/垫/挂钩等表面：优先真实Actor功能点；旧数据缺该记录时，模型读原图补表面位置。

原H5有机器人姿态和相机，原ZIP还保留seed.txt、_traj_data和scene_info。已按原seed与`eval_mode=False`复现药瓶、挂杯、面包锅初景；资产一致。原相机640×480，当前探针320×240；外参差0，按2倍缩放后内参差0。注意原JPEG的OpenCV通道约定，不能直接把PIL解码与canonical混比。

Actor.get_point使用`T_world_actor @ scaled_local_functional_matrix`。药瓶垫functional:1得到原图约(192.96,207.60)，挂杯rack functional:0约(588.13,21.53)；已替换两条轨迹对应的静态目标。锅会移动，初始锅内点只用来核接口，没有把它当后续投放目标。

新采集在每个动作前保存Actor位姿及functional/target/orientation点，编码为NPZ中的UTF-8 JSON数组；不进入agent观察。转换器保留到native sidecar，模型可返回point_id和参考帧，由程序投影。实现scene_points.py、recovery_capture.py、prepare_collected_successes.py、robotwin50_native.py、review_destination_points.py。旧专家移动对象的全程API回放仍未覆盖，不能称2500条都来自API。

本轮的选择来自固定版本RoboTwin源码、[GR00T2 G.2](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102)的事件点与[MOKA](https://arxiv.org/html/2403.03174v1)的功能点/目标点分工；按需规划器和取图复用属于本实现的性能改动，以上述动作/图像实测验收。
