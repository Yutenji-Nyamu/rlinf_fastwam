# 本轮全部提问与交付核对

当前阅读入口：[17统一交付](17_CURRENT_DELIVERY_20261204.md)。旧完整清单保存在[交卡前版本](archive/14_REQUEST_AUDIT_before_visual_priority_20261204.md)。按问题归并，保留已完成与仍在运行的区别。

| 用户要求 | 本轮交付／当前状态 |
|---|---|
| 原始MD/ZIP想法、主干和次要分支、工程树 | 已提取并整理；[04实现树](04_BASELINE_AND_ENGINEERING_TREE.md)，当前主线一份数据/一次SFT |
| RPent架构、旧链与最新仓库、为什么支持我们 | [02组件](02_EXISTING_STACK.md)及[17第1节](17_CURRENT_DELIVERY_20261204.md#1-先看懂一条链)：agent推理/工具编排/低层动作分工；旧新分支保留 |
| 点怎么画、用SAM还是agent代码 | 同一固定renderer；Codex给点，grounding/SAM辅助定位。[10](10_AGENT_TOOLS_AND_RECOVERY.md)；SAM在线分割实例尚未跑完，按真实定位失败接入 |
| 标记太小、样式不统一、先不加线 | 圆/十字、两臂颜色、黑边统一；640宽r12，实际224模型输入可见性已看。[11](11_INPUT_OUTPUT_EXAMPLES.md) |
| G.2是什么、为何参考 | GR00T2附录Agentic Manipulation；细语言、事件点、阶段重规划依据。[08](08_RECIPE_SOURCE_MATRIX.md) |
| 监视是agent写函数，触发才回来 | 已跑通146动作/3块常驻monitor实例；Code-as-Monitor依据；后续根据自然失败归类写对应函数。[11](11_INPUT_OUTPUT_EXAMPLES.md) |
| 现在是否遵循标记，真实输入输出 | 原模型左右十字实际反例，两次均放左；输入、轨迹、状态、动作均展示。[11](11_INPUT_OUTPUT_EXAMPLES.md) |
| 一份数据视觉＋细语言，不要砍一半或多加实验组 | 已统一Task goal＋Current instruction、标记头图、原腕图/state/action；只保留一个SFT组。[04](04_BASELINE_AND_ENGINEERING_TREE.md) |
| 展开训练样例、按任务看图 | 对话内可交互50任务/阶段/帧；[11](11_INPUT_OUTPUT_EXAMPLES.md)给A2B、按铃、开盖、堆叠与恢复数值 |
| 全50任务都具备接口，非抓放怎么处理 | 2500局原数据齐；用户批准操作/接触圆替代抓圆，方向用细语言。标签仍续补/复查。[12](12_ROBOTWIN50_DATA_AND_LABELS.md) |
| 标注有没有Codex，在哪里、模型与额度 | 服务器SDK为每局调用云端gpt-6.1-sol；与桌面同登录账号；当前聊天开发/调度/复查。[17第2节](17_CURRENT_DELIVERY_20261204.md#2-到底是哪里的-codex谁付额度) |
| 看实际标注过程、检查corner case | 导出3条输入与回答；倾倒任务多次补帧后完成；213个首批候选重新读原图/训练标图，复查误报已裁定；续跑中。[17第3节](17_CURRENT_DELIVERY_20261204.md#3-标注怎样迭代看一条真实工作过程) |
| 剩余550局全部再处理 | 已分组重试，推进到2400余局；剩余项沿补帧证据继续，最终数量见17现场表，未写成2500完成 |
| sudo全局看看别人是否用我们Codex | 已检查进程、个人目录和活动SDK临时目录；其他当前登录账号不同，无其他进程用我方CODEX_HOME；700/600权限。[17第2节](17_CURRENT_DELIVERY_20261204.md#2-到底是哪里的-codex谁付额度) |
| 恢复依据、pipeline、一两条样例 | Agentic-Teacher真实失败→前缀重放→程序调试→成功段；受控掉落1193动作样例已通。新增在线麦克风交接208动作自然成功，真实失败恢复尚待回执 |
| 自然成功是否有用 | 保留并同法标注；原按铃120动作、堆三块456动作已过loader，新采成功继续增加 |
| 各任务几十条/64条，复用并行与batch | 已替换3200回合队列；每卡常驻模型＋8环境，模型B1–64和8路真实RPC已测。[16](16_PARALLEL_COLLECTION.md) |
| 训练更新什么、参数依据、batch含义及其他模型 | [09完整说明](09_TRAINING_AND_MULTITASK.md)：全参数flow-matching、Sidney优化、FSDP、micro/累积/global/环境区别、原论文配置 |
| 更大batch、显存和利用率、暂定32 | B16/32/64真实更新已测，B32吞吐31.11窗口/秒、68.8GiB、约91%；已采用两卡micro16/累积1、50k |
| 针对RoboTwin50多任务找共识 | Sidney、Motus、StarVLA、TurboVLA原作者配方对照；一个模型联合、统一动作合同、逐任务评价，batch依硬件测。[09](09_TRAINING_AND_MULTITASK.md) |
| GRPO长等待，识别错误自动重启 | 原owner每5秒检测supervisor退出、归档崩溃日志、按原清理与完整检查点续训；CPU检查通过。[13](13_OPERATION_AND_RECOVERY.md) |
| FP32具体改什么、依据、从头且其他不变 | 已从原始权重重启；主参数/AdamFP32，主要计算仍BF16，冻结VLM不改。CP1更新和CP2恢复验收；当前完整CP47 |
| GRPO曲线、历史实验、原因、256→512 | 新图至CP47、独评至CP40；逐局定位后两瓶、KL/梯度、阶段用时归因；六版历史及原论文复读，未擅改512。[17第6节](17_CURRENT_DELIVERY_20261204.md#6-grpo-为什么下降本轮找到什么) |
| 5/6先质量遵循，再GRPO | 已实际交卡，数据/恢复/SFT优先；旧GRPO检查点与保护权重保留 |
| 网页不要登录、轻量东西自动上云、记忆教训 | 改为对话直接交互；轻量图片已推原大仓，本轮源代码/结果继续自动同步；一句话已写AGENTS、项目上下文及用户指定memory更新目录 |
| 完整数据集Release | 完整joint构建/复查后打包；当前还没有完整新数据集，继续准备，不重复索取已有发布授权 |

**仍需产出的结果：** 全部2500标签与候选复查完成；3200自然回合及成功恢复；完整joint；一次正式SFT；50任务训练前后结果。采集、补标、复查与SFT已进入执行链；训练后评价在新权重产生时接入。
