# 真实失败怎样恢复，以及哪里丢过成功样本

### 三层各解决什么

1. **官方动作和仿真真值。** 重放策略实际执行过的前缀。从介入状态读取物体位姿、功能点、哪只手夹住什么，以及官方成功条件。能确定剩余步骤时，直接调用该任务 Python 文件中的动作。例如左手已托住双耳锅，右手去抓另一个把手。每次实际动作都保存三相机、状态、动作和仿真反馈。[官方动作怎样从中途接手](39_RECOVERY_ITERATION_MUG.md)
2. **服务器上的 Codex。** 规则找不到适用步骤时，Luna 中档定位失败，Terra 中档看当前状态、官方代码和上一次执行反馈，编写恢复程序。最后一次困难尝试使用 Sol 中档。记录中有完全兼容的旧程序时直接重放，免去相同的生成调用。[教师程序生成](../../../exports/visual-steering-1202/inference/generate_teacher_program.py) · [原程序重放](../../../exports/visual-steering-1202/inference/teacher_interface_replay.py)
3. **跨场景改流水线。** 对照同一错误的调用行、实际动作数和最后的原生判定。共性问题改在每个教师共享的接口。设施故障恢复尝试机会。只有原始策略真实失败、纠正动作实际执行、仿真达到成功条件的场景才进成功恢复数据。[按调用逐条查错](../../../exports/visual-steering-1202/ops/inspect_teacher_contract.py) · [按原始记录核实成功](../../../exports/visual-steering-1202/ops/reconcile_teacher_contract.py)

### 哪些尝试成功了

12 月 6 日 21:53–23:53，按结束时间统计。139 次发出修复程序的尝试救回 11 个场景，含 27 次执行超时。另有 6 次在产生程序之前就遇到路由、场景启动或种子不匹配。两小时内仅涉及罐子入锅、双耳锅、药瓶上垫三类。其中罐子救回 9 条，药瓶救回 2 条。[逐任务与分路线统计](../../../exports/visual-steering-1202/public/recovery-layer-audit-before.json)

| 修复程序来源 | 救回 / 尝试 | 各自接到的场景 |
|---|---:|---|
| 官方任务代码直接执行 | 7 / 16 | 手中物体和下一项官方动作能确定 |
| GPT-6.1 Terra 中档 | 2 / 83 | 常规修复、第一次修复后的调整 |
| GPT-6.1 Sol 中档 | 2 / 40 | 前两次仍失败的场景 |

相同两小时内，按会话开始时间统计，恢复生成折算 56.55 标准 credits，其中 Terra 21.53、Sol 35.02。另有找介入点 2.06、初标 3.73、验点 32.86。单位为标准费率估算。时段内约 42% 的环境时间用于启动和重放，约 6% 用于等待生成，约 52% 用于实际纠正动作。历史上，困难场景最后一次用 Sol 高档为 0/44，中档为 6/107。两批任务不同，本轮继续用中档。[用量明细](../../../exports/visual-steering-1202/public/teacher-contract-usage-window.json) · [计时、档位和两卡利用率](../../../exports/visual-steering-1202/public/recovery-tier-timing-1206.json)

### 两个实际例子

**双耳锅 100015。** 原策略 400 步后仍失败。重放至第 133 步，程序用右手补抓，随后 162 个真实动作达到原生成功条件。程序在读取工具返回值时报错，旧外层丢掉了这条成功。现已核对每一步的种子、动作编号、图像和终局，收回完整 295 帧，走通训练读取。[看关键帧](http://127.0.0.1:9045/?source=recovered&task=lift_pot#seed-100015) · [原始终局回执](../../../exports/visual-steering-1202/public/lift-pot-100015-recorded-terminal.json)

**药瓶上垫 100001。** 旧程序第一句取场景数据便因 `.data` 报错，机器人一步未动。复用同一份程序重放原来的 159 步，头图、14 维状态和两臂 TCP 位姿均逐元素相同。第一次旧代码复测实际执行 1,442 个纠正动作，25 分钟到时仍未成功。最后一帧药瓶和垫子沿桌面横向相距 33.85 厘米，官方要求小于 3 厘米。对同一任务的另一个失败场景 100053，代码能确定手中物体，直接从官方放置步骤接手，79 步原前缀加 724 步纠正后成功。两条都没有调用模型重新写程序。[同一入口的复测](../../../exports/visual-steering-1202/public/pill-100001-interface-replay.json) · [终点物体位置](../../../exports/visual-steering-1202/public/pill-100001-observed-geometry.json) · [超时记录](../../../exports/visual-steering-1202/public/pill-100001-timeout.json) · [官方动作成功回执](../../../exports/visual-steering-1202/public/pill-100053-official-recovery.json)

本轮查到历史上 47 个场景遇到同一种返回值错误，24 个在动手前退出，22 个已执行动作但最后一帧仍未成功，1 个已达到成功条件。离线接口现在支持两种历史读取方式，工具提示改为给出真实字段。历史受影响程序保留原代码，按空闲槽重放。另为 20 个场景补回了 34 次没有开始操作的设施故障机会。[47 个场景与具体出错行](../../../exports/visual-steering-1202/public/teacher-contract-cases.json) · [设施故障明细](../../../exports/visual-steering-1202/public/recovery-setup-refunds-1207.json)

药瓶 100050 还暴露了另一类问题。左手已打开，但官方抓取方法没有产生抓姿，程序在构造动作时才报错。现在给下一次修复保留具体的手、物体、接触点和零步执行结果。若规划请求超时，则单独记录等待的是哪个抓取请求。一次抓取动作正常结束时，工具会再读取实际接触的指爪数和是否夹住物体。服务器 Codex 据此决定换抓姿还是继续搬运。[离线教师](../../../exports/visual-steering-1202/inference/behavior_recovery_smoke.py) · [真实动作工具](../../../exports/visual-steering-1202/inference/expert_stages.py)

放置也复用同一读数。若抓后与开始放置前对同一只手、同一物体都测得零指接触，代码立即报告 `object_not_held`，省掉一次空手放置。两次读数之间重新抓到物体时照常执行，单指接触也继续执行。该改动通过运行测试，实际新增救回数按后续原生终局统计。[运行测试](../../../exports/visual-steering-1202/public/recovery-layers-tests-1207.json) · [本地队列与实际样例](http://127.0.0.1:9045/status.html#recovery-layers)
