# 185 · 抽屉先让 GAR 做，再让 Agent 检查

[论文和 183 实测](rua185.md) · [抽屉 28 个草稿与两套输入](reviewkit185.md) · [下一轮规划](plan185.md) · [已验证的控制接口](baselines183.md)

**GAR 先生成一段双臂动作，Agent 只决定放行或改哪几个点。** 下文是新接口设计。以往 183 由 Agent 先给动作，尚未运行这里的审阅流程。

## 多轮上下文里有什么

|版本|开局|下轮能看到什么|
|---|---|---|
|Fast-RUA 官方 RT2|任务、步数预算、桌面高度、双臂初姿和初始相机图。每局新建 Python 会话。|同一轮可连续调用工具，变量和函数跨轮保留。回复和调用按顺序追加，工具按调用编号回传打印、末表达式、报错、已用步数和轮数。主动 `look` 才追加新图。|
|PEAR 原文|任务、相机和坐标说明，当前手姿、爪宽和图像。|每轮一次双臂增量 JSON，执行到位或受阻后，新的状态和相机图作为下一条用户消息。保留本局历史，无 Python 会话。|
|183 移植|两者都给当前三图和状态。0 号成功版另有 8 个参考点和分工，PEAR 多给了 340 号的 11 条操作。|保留首轮及最近七轮。Fast-RUA 解析白名单数值调用，每次重新建变量表。`state/look` 的返回值没有转发给模型。下一轮重新送图、当前状态和完成、试算或错误摘要。0 号一次写完整段是该提示的要求。|

官方 Fast-RUA 里，`measure` 给估计中心、尺寸、角度及误差，`goto` 报到位、受阻和实际姿态，`gripper` 报指宽和可能夹住的状态。图片每轮最多回最后 8 张。RT2 默认超过 20 张或字节预算后，按旧到新把非首图换成文字占位，降到 14 张和字节低水位，文字记录仍在。[论文 §3.1](https://arxiv.org/html/2612.06021#S3.SS1) · [任务卡](https://github.com/roboterax/Fast-RUA/blob/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/harness/src/rua_harness/benches/robotwin/session.py#L122-L155) · [工具及返回值](https://github.com/roboterax/Fast-RUA/blob/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/harness/prompts/robotwin/03_api.rgb.md) · [多轮调用](https://github.com/roboterax/Fast-RUA/blob/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/harness/src/rua_harness/runtime/episode.py#L204-L349) · [图片淘汰](https://github.com/roboterax/Fast-RUA/blob/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/harness/src/rua_harness/runtime/conversation.py#L92-L115) · [默认配置](https://github.com/roboterax/Fast-RUA/blob/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/examples/eval/eval_robotwin.sh#L28-L33) · [PEAR 原实现](https://github.com/mit-han-lab/pear/blob/78dd35ea0d22f482785fc0a437306631407d8364/pear/agent_loop/agent_loop.py#L86-L150) · [183 本地回包](baselines183/agent.py#L80-L118)

## 共用输入和回合

1. 观察时刻记为 `t`，已执行 t 步。给 GAR 当前三机位、原指令和本体状态。无引导先生成 160 步，审阅仅展示可执行的 `H=min(160, 剩余步数)` 步。局部槽位 1 是全局第 t+1 步。
2. 用正运动学把左右指垫中心、朝向和夹爪指令投到当前头图，附上每次开合、接近及转折处的槽位、数值和前后轨迹。保留原图。画出的点是计划，尚未测到未来的抓持结果。
3. 接受就执行已审版本。修改则在同一观测、风格和噪声下，把指定末端目标逆解成关节引导，夹爪单独占项，按[现有上限](react_eval142.py#L23-L29)合计最多四项。GAR 重生整段，更新版本号，展示新轨迹与要求的实际偏差，再确认。只执行确认版本。收到新观测后更新 t，清除旧版本可执行权限。

两者共用下面的每轮消息，分别配后面的系统模板。先比较相同图像和机器人信息。额外给 Fast-RUA 的感知工具、给任一方的参考点或示范分开登记。

```text
Task: {instruction}
Observed after {t} commands: {robot_state}. Cameras: {head, left_wrist, right_wrist}.
Last executed: {previous_version, executed_slots, observed_feedback}.
Proposed only: {version}, slots 1..{H}. {projected_paths, indexed_poses_and_grip_commands}
Previous review at this same observation: {requested_targets, residuals_or_IK_error}.
Check which hand approaches what, wrist direction, closing and release timing.
Accept this version or specify only the keypoints to change. Do not execute motions.
```

**Fast-RUA 模板。** 拟新增只读草稿查询和两个审阅工具，沿用 Python 会话，禁用直接驱动机器人。一个调用可以先查多个槽位再决定。需要测量时可另开保留官方感知工具的版本。

```text
Use python(code). draft.at(slot, arm) returns the proposed pad pose and opening.
Reply with draft.accept(version) or draft.edit(version, points).
Each point sets either xyz (absolute world metres, optional pitch/yaw/roll in degrees)
or opening (0 closed, 1 open). Unspecified fields are not targets.
Read the returned version and residuals before accepting. Never reuse a stale measurement.
```

**PEAR 模板。** 沿用相对量和单个 JSON 结尾，增加审阅状态和槽位。每次只提一个修正点，未变更的槽位继续由 GAR 生成。

```text
End with one fenced JSON object. Use {"version":"v1","decision":"accept"} or
{"version":"v1","decision":"edit","slot":67,"arm":"right","delta_cm":[6,0,0]}.
Specify one of delta_cm, delta_rpy_rad, or opening (0 closed, 1 open).
Deltas are relative to the displayed pose at that slot, in the PEAR robot frame.
This changes a draft. It does not move the robot. Read the revised draft before accepting.
```

**同一处修正示例。** 假设右手第 67 步比把手还差 6 cm，Fast-RUA 世界坐标为 `[-0.012,-0.028,0.867]`。Fast-RUA 可交 `draft.edit("v1",[{"slot":67,"arm":"right","xyz":[-0.012,0.032,0.867]}])`。PEAR 可交 `{"version":"v1","decision":"edit","slot":67,"arm":"right","delta_cm":[6,0,0]}`。按[两套坐标](baselines183/oracodec.py#L7-L11)得到同一个目标。若手已到位却提前闭合，就改爪宽时序。[0 号拆分回放](baselines183/pear_closure.json)验证过这种错误，原来拉出 0 mm，拆分后拉出 156.32 mm。示例数值只解释接口。

## 已核对的 7 对样本 · 只供事后评分

[182 中测抽屉](hub182_cases.csv)自主成功 41/48。按清单顺序取全部 7 局失败，每局配同一来源分组内首个未用的成功例。5 对是补进训练池的初景，2 对是池外初景。每对各有两条独立闭环。[核验脚本](agent185.py)读取[完整历史卷](hub182_assets.md)，逐局核了原始提案与执行前缀、动作摘要、状态和三相机帧数。失败均为 5 段 700 步，对照均为 2 段 253–264 步。

**先给两个 Agent 相同的 28 份待审草稿。** 每局只取 t=0 和 t=160 两个共同观察时刻。各自从当前画面判断，不展示剩余段数。第一段改动后一旦执行，下一观测必须来自新分支。下表两个数字依次为失败与正常，单位 mm。

|失败 / 正常|前 80 步物体最大水平位移|全局最大抬升|先检查什么|
|---|---:|---:|---|
|877 / 871|484.6 / 6.6|52.2 / 178.2|左手下探前的指尖净空。第 160 步物体已低于初始约 740|
|1873 / 553|76.1 / 22.5|178.1 / 174.9|能抬起。左爪首次重新张开的命令过半在 196 / 250 步，查是否过早放开|
|1519 / 1842|75.7 / 26.7|40.2 / 180.3|左手对准和夹持，右手已把柜子拉出 169.2|
|1895 / 964|555.0 / 6.2|40.0 / 171.9|物体在首段掉落，优先检查接近路线|
|1604 / 816|3.4 / 6.2|202.8 / 177.1|检查搬运和松手，末端物体相对抽屉中心 x 偏差 −145.9|
|1997 / 1619|10.8 / 9.4|184.7 / 164.9|检查放置横向位置，最终 x 偏差 −69.8|
|1097 / 1323|21.2 / 17.8|183.3 / 189.2|检查放置深度，最终 y 偏差 +59.6|

既有物理反应式救回后三局，前四局仍失败。先查首段时，877 和 1895 的左爪首次闭合命令过半分别在第 56、57 步，正常对照在第 56、55 步。单靠闭爪早晚很难分出这两对，需把画面中的物体和计划中的两指路径一起看。[逐局量化记录](evidence/agent185.json)

**防止提前给答案。** 从 [tape](rollout182.py#L85-L148) 按当前调用取 `images[k]`、`states[t]` 的本体字段、当时标定和 `raw[k]`，附原指令和截至 t 的实测历史。打乱顺序、用临时编号。隐藏种子、来源组、样例配对、全局成败、后续画面与动作、`world`、反应式记录及本页评分数据。两组都按 700 步任务上限计算剩余预算，不能用实际终止步裁草稿。

## 调试时怎样定位

|现象|用哪一项复核|
|---|---|
|Agent 放行，执行出错|先看原图能否辨识风险，再查投影是否与真实末端同坐标。只有风险当时可见且投影正确，才记作漏判。|
|要求修改，动作没有按要求变|先核槽位、左右手、单位、抓取点和逆解。逆解可达且引导正确，再用正运动学量重生成后对应槽位的位置、角度和爪宽误差。|
|已满足关键点仍失败|比较关键点前后的进场路径与夹爪时序，再看下发和实测手姿是否相符，区分目标选错、中间路径碰撞和跟踪偏差。|
|原本可成，被改坏|同一起点各执行原稿和改稿，按整局结果记损失。独立报告救回、改坏、确认次数、重生次数和整局耗时。|

这 14 局用于调试。历史记录能复核原稿及异常发生时段，改稿有没有救回需要实际闭环。已实际生成匿名输入并核对 877 号首段图像，尚未执行 Agent 的审稿和重画。
