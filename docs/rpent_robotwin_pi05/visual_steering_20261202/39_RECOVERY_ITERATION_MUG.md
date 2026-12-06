# 从真实失败现场复用 RoboTwin 官方专家

**恢复教师可以直接用仿真真值。** 旧接口把官方任务源码、头图、深度和机械臂位姿交给 Codex，再让它用移动和开合指令重写动作。它能读出某个像素的表面坐标，却难以从那里推算杯柄如何套进挂钩。这是教师接口的设计问题。50 份已安装的任务源文件都有 `play_once` 和原生成功判定，其中 49 份用官方抓取，39 份用官方放置。[50 任务源码清点](../../../exports/visual-steering-1202/public/official-task-recovery-map-1206.json)

截至 20:32，正式队列在 19 个任务、332 个失败场景中执行过 832 份不同的修复程序。825 份含有按图像像素查三维坐标的代码，16 份引用专用的官方挂杯姿态接口。这里按已执行程序的源码计数，同一程序可以引用两种方法。定向复测另计。[实际程序汇总](../../../exports/visual-steering-1202/public/teacher-interface-audit-1206.json)

**同一条真实失败已经救回。** 挂杯 100038 原先连续三次失败。重放原策略 239 步，确认图像、关节和两腕位姿一致，直接调用官方挂杯计算所需的杯柄与挂架功能点。504 个纠正动作后右手松开，两个水平误差为 3.0 和 −5.0 毫米，杯柄高 875 毫米，原生判定成功。该次写程序模型调用为零。原前缀加恢复共 743 帧，已走完专家数据的阶段标注、画点和训练读取。另一个种子 100024 只改计时，同一程序多走 96 个动作就成功，单独计入计时修复。[实看 743 帧轨迹的关键帧](http://127.0.0.1:9045/?source=recovered&task=hanging_mug#seed-100038) · [官方几何回执](../../../exports/visual-steering-1202/public/mug-expert-pose-100038-1206.json) · [同程序计时回执](../../../exports/visual-steering-1202/public/mug-split-budget-100024-1206.json)

**每次接手先看失败现场，再选官方动作。** 杯还在桌面时需要抓取，右手已经夹住杯时直接挂杯，杯子已经掉落时回到原失败轨迹中尚能抓回的位置。离线教师现可查询真实物体位姿、功能点和分臂指爪接触，调用原任务的单臂抓、放、开闭和位移，通过已有执行器逐动作保存图像、状态和动作。已写好的挂杯或盖章阶段匹配时直接运行。其余情况把当前场景真值和原任务源码给 Codex 适配。双臂同步段和各任务的中途接手条件还需逐项用实际失败验证。在线 π0.5 与高层指挥沿用原观测接口。[共用动作入口](../../../exports/visual-steering-1202/inference/expert_stages.py) · [挂杯阶段](../../../exports/visual-steering-1202/inference/mug_official_stage.py) · [盖章阶段](../../../exports/visual-steering-1202/inference/stamp_official_stage.py)

17 个单物体任务的持物阶段已接到同一处实现。程序调用本机安装的任务 `play_once` 计算目标，求目标时关闭运动，取得 `place_actor` 的原参数后再实际执行。锤子落在方块的官方功能点，左右放置保留各自的 13 厘米偏移，摆杯沿用杯垫的功能点。当前手的两个指爪都要与该物体有接触才走这个分支。用全部 17 份已安装任务函数检查了目标与参数。这项代码测试和真实场景的恢复成功分别记账。[接手执行器](../../../exports/visual-steering-1202/inference/held_official_stage.py) · [原函数测试](../../../exports/visual-steering-1202/inference/test_recovery_route_feedback.py)

第二个真实挂杯场景 100047 同样从原第 239 步接手，沿用与 100038 相同的代码，497 个纠正动作后原生成功。盖章 100049 在第 399 步确有右手双指接触，但从当时的握姿到官方盖章姿态没有可执行路径，零纠正动作。原轨迹第 65 步有一次真实合爪，当时印章还在桌面。第 64 步可作为重新执行官方抓、抬、盖三步的入口。[第二条挂杯回执](../../../exports/visual-steering-1202/public/mug-expert-pose-100047-1206.json) · [盖章第 399 步](../../../exports/visual-steering-1202/public/stamp-official-stage-100049-1206.json) · [第 64 步的来源](../../../exports/visual-steering-1202/public/stamp-pregrasp-entry-1206.json) · [官方盖章源码](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/stamp_seal.py)

从第 64 步重新抓取的复测执行了 535 个纠正动作。印章随右爪从 740.7 毫米升到 790.6 毫米。在向色块上方接近时，规划器返回 `Fail`，印章还距目标 138.6 和 121.1 毫米，官方容差为每个水平方向 10 毫米。这次没有模型调用，轨迹保留为诊断，不进入训练包。[逐段执行结果](../../../exports/visual-steering-1202/public/stamp-pregrasp-stages-100049-1206.json) · [官方判定和末端误差](../../../exports/visual-steering-1202/public/stamp-pregrasp-residual-100049-1206.json)

同一种子再直接运行服务器安装版原封不动的 `play_once`，分别从初始状态和原轨迹第 64 步开始，两次都规划失败。两次接手的印章位置和朝向都和原录像完全一致。安装版预放置距离为 10 厘米。RoboTwin 官方 `11702113` 的同一函数已改用 3 厘米，源码说明夹爪朝下时，较远目标上方 10 厘米的接近姿态可能超出可达范围。[安装版原样运行的两次对照](../../../exports/visual-steering-1202/public/stamp-native-control-100049-1206.json) · [上游固定版本](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/envs/stamp_seal.py#L116)

将 50 个任务的专家函数与同一上游版本逐个比对，5 个任务的 `play_once` 有变化，分别是挂杯、开微波炉、瓶子进垃圾桶、物体进柜子和盖章。50 个任务的 `check_success` 均一致。当前在盖章教师中复现 3 厘米设置。其余差异登记在清单里，保留原版结果和同场景复测的可比性。[逐任务差异](../../../exports/visual-steering-1202/public/upstream-official-task-comparison-1206.json) · [安装版与任务源码缓存核对](../../../exports/visual-steering-1202/public/official-task-recovery-map-1206.json)

第 64 步的同场景比较保留了两份独立回执。两个版本接手时的头图、关节状态和双腕位姿一致。第 1、268、535 个动作及对应印章位姿逐项相同。3 厘米版本继续走到了第 794 个纠正动作，随后用完这次 25 分钟的录制时间。该次没有终局，未计为成功。[同场景动作对照](../../../exports/visual-steering-1202/public/stamp-matched-approach-1206.json) · [25 分钟录制回执](../../../exports/visual-steering-1202/public/stamp-upstream-pregrasp-100049-1206.json)

直接在仿真中从同一第 64 步运行官方 `play_once`，只将安装版的接近距离改为上游 3 厘米，规划与终局均成功。右手松开，印章与目标的横纵误差分别为 5.63、1.13 毫米。这次对照只记录终局。正式流程如遇官方持章放置当场被规划器拒绝、零动作执行，下一次现有重试便改从真实合爪前的可抓位置接手，调用官方抓、抬、放。原失败和每次介入点分别保存。[官方程序终局回执](../../../exports/visual-steering-1202/public/stamp-upstream-native-control-100049-1206.json) · [接手条件](../../../exports/visual-steering-1202/inference/official_entries.py)

逐动作录制也完成了同一条恢复。第 64 步接手后执行 971 个纠正动作，合计 1,035 帧。末帧双爪张开，横纵误差为 2.90、1.50 毫米，官方判定成功。写程序调用为零。该段录制用时 28.8 分钟，超过原来的 25 分钟。盖章的这类重抓现有 40 分钟录制时间。1,035 帧已通过专家标注、目标点复核和训练读取。并排实图中，青色圆点指右手抓章的位置，十字指灰块中心，完成、松爪后清除标记。[看盖章实图](http://127.0.0.1:9045/?source=recovered&task=stamp_seal#seed-100049) · [录制回执](../../../exports/visual-steering-1202/public/stamp-upstream-pregrasp-40m-100049-1206.json) · [录制末帧的真实误差](../../../exports/visual-steering-1202/public/stamp-recorded-final-100049-1206.json)

双耳锅暴露了另一处共性错误。最初 41 份正式现场记录都有锅的位置，却都漏了两个把手。刚体与关节物体的坐标字段不同，关节物体还需要指定部件的坐标系。教师现在沿对象自带的字段表与部件位姿读点，夹持判定也比较实际接触的部件。修订后，种子 100033、100052 的现场均取得左右把手的三维坐标。写程序时 Codex 看到对象和点名，执行时程序通过 `expert_scene()` 读取当下坐标。新版在程序结束时另外记录实际调用次数。[现场与坐标](../../../exports/visual-steering-1202/public/active-official-teacher-1206.json)

双耳锅 100052 实测了两种接法。第 53 步的锅位姿与关节状态和原实录一致，两手各只有一根手指接触锅，左右夹爪距各自把手约 61、15 毫米。直接跑原专家时，锅高 800 毫米，未达到官方 820 毫米下限。第二次先用原有开爪、退回动作解除错误接触，两步均完成，接下来的双臂抓把手仍规划失败，抬升没有执行。两次均未计入训练数据。[直接接手](../../../exports/visual-steering-1202/public/pot-native-control-100052-1206.json) · [松爪再抓的逐段结果](../../../exports/visual-steering-1202/public/pot-clear-wrong-grasp-control-100052-1206.json) · [官方双臂抓取与成功判定](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/envs/lift_pot.py)

正式队列也用到了共用的持物阶段。把罐子放在锅旁的 100010 号场景中，教师从第 133 步的持罐状态接手，自动调用该任务官方放置阶段。执行 319 个真实纠正动作后，第 452 步原生成功。修复程序没有调用模型生成。452 帧已通过专家标注流程和训练读取，原前缀与纠正段在网页中连续展示。[实看罐子轨迹](http://127.0.0.1:9045/?source=recovered&task=move_can_pot#seed-100010) · [正式队列的程序与终局](../../../exports/visual-steering-1202/public/active-official-teacher-1206.json)

截至 22:39，正式队列自动选用该阶段 6 次，3 次已有原生终局。100010 和 100016 均成功，后者从第 106 步续跑 508 个纠正动作。100012 走了 502 个纠正动作，原生判定失败。定向挂杯和盖章复测在上述 6 次之外。

12 月 6 日 18:46–19:46，恢复队列完成了 32 次有结果的尝试，全部是挂杯，成功 0 次。两卡分别有约 90% 和 92% 的平均活跃率。按环境实际占用时间，初始化和重放原动作占 56.5%，生成程序占 6.7%，执行程序占 36.7%。同窗恢复调用按标准费率折算约 39.72 credits，其中末次 Sol 中档约 29.12。[执行与资源](../../../exports/visual-steering-1202/public/recovery-stage-iteration-1206.json) · [恢复结果](../../../exports/visual-steering-1202/public/recovery-causes-iteration-1206.json)

| 从实录发现的问题 | 对应改动 |
|---|---|
| 38 次挂杯程序已经动起来，在启动后 1,497.6–1,499.5 秒停止写帧，缺少最终判定。旧流程给重放、写代码、机器人动作合计 1,500 秒。跨任务截至 20:03，有 11 个任务、138 个场景共 226 次出现相同现象。 | 共用执行器给已经开始真实动作的修复程序从代码启动起最多 25 分钟。原来的准备时限继续约束初始化、重放和生成。仍超时时保留在哪一步停、实际做了多少动作，下一次修复能看到最后一张实拍图。 |
| 到 19:50 为止，有 36 次挂杯尝试实际移动且写出了原生结果。末动作前，36 次杯柄均超出水平容差，其中 34 次高度也不足。17 次杯子总位移不足 5 毫米。 | 仿真恢复程序可读取杯柄与挂钩的毫米误差、杯子高度和夹爪开合。在右手已实际持杯时，用官方两段动作几何把杯柄套入挂钩，再由原生环境判断松爪后是否成功。 |
| 两个场景的旧介入点里杯子已经在地面。 | 定位器结合三相机实图和原轨迹中杯心高度选择失手前还可纠正的时刻。保留原自然失败、原介入记录和新版试验的独立回执。 |

挂杯的官方判定要同时满足杯柄相对挂架中点的两个水平误差各小于 20 毫米，杯柄高于 860 毫米，右爪张开。官方程序以杯柄和挂架的功能点计算接近、就位两组姿态。几何接口仅供离线仿真恢复教师调用。录入训练集仍要求原策略失败、介入点未完成、有实际纠正动作、最终原生成功。[RoboTwin 挂杯任务](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/hanging_mug.py) · [功能点姿态计算](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/_base_task.py) · [逐轨迹核验](../../../exports/visual-steering-1202/public/verified-recovered-positives-1206.json)

同场景试验各自保留实际执行日志。100024 用原来逐字节相同的修复程序单测计时修订，100038 从相同种子、同一介入动作数测试官方几何。这两次仿真均没有重新调用模型写代码。[同场景回执与跨任务统计](../../../exports/visual-steering-1202/public/recovery-iteration-progress-1206.json) · [比较脚本](../../../exports/visual-steering-1202/ops/recheck_mug_recovery.py)

**选介入点也做了两轮实测。** 100035 原先选第 239 步，杯体参考点仅高 60 毫米。给 Luna 中档同一段实录的高度信息后，它选到第 59 步，杯子在桌面，左爪刚压偏。100022 在原来两张抽帧之间掉落，第一轮仍找不到可纠正的状态。程序用 8 张掉落前后的真图替换重复地面图，总数仍是 16 帧。用同一模型再看，找到第 26 步的杯沿接触，高度从原入口的 29 毫米变为 740 毫米。这两项结果验证的是介入位置。[第一轮](../../../exports/visual-steering-1202/public/mug-fall-entry-1206.json) · [补密抽帧后的同场景结果](../../../exports/visual-steering-1202/public/mug-fall-refined-1206.json)

大仓保留两组可直接查看的实图。[盖章从接手到松爪](../../../exports/visual-steering-1202/public/stamp-100049-recovery-stages.jpg) · [挂杯的九张标注图](../../../exports/visual-steering-1202/public/mug-100038-recovery-stages.jpg)

按模型分项的用量来自最近一小时各独立会话的累计计数，包括缓存输入。它反映相对开销，实际账户扣量取决于订阅结算。[对应时段用量](../../../exports/visual-steering-1202/public/recovery-and-annotation-usage-1946.json)
