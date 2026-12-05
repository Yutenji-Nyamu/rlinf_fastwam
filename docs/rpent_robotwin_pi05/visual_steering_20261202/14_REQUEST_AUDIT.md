# 本轮全部提问与交付核对

12月5日晚，官方专家数据已完成 2,500/2,500 条、549,787 帧复核，从数据包逐任务验证读取并发布修订版。新增回合分自然成功、恢复成功、真实失败和设施跳过，本地状态页另列等待恢复数。GPU 顺序已调整为采集与恢复、新终点 GRPO、正式视觉 SFT 和评价。新增数据在正式 SFT 前沿用专家标注流程，交互复核并发布联合版。[数据与队列](33_EXPERT_RELEASE_AND_QUEUE.md)

12月5日晚新增追问已归档：[32](32_RANDOM_REVIEW_AND_CONTACT_FIXES.md)。逐项覆盖：Git流程链接、54条未展示随机轨迹、全150条交接拆段检查/100条叠块250次抓点检查、默认补腕图、GR00T2原配色与可读性、初标旧规则清理、3条自然成功标签、当前逐任务采集/速度/存储，以及一份joint/一次SFT/50任务评价分别做什么。动态状态见21，不把后台排队写成全量完成。

最新额度要求：从用户重置起恢复常规档位，已应用到服务器model_budget.json；三个子智能体结束，不继续扩大；实际新回执已出现Terra medium。详见[24](24_CODEX_QUOTA_AND_MODEL_CHOICES.md)。最新参与程度：每轨迹模型回合＋程序投影绘图＋当前聊天外层实际审图；初标100条堆块曾由规则生成，本轮v4同样覆盖，详见[31](31_PIPELINE_REVIEW_LOOP.md)。

当前入口为[00索引](00_INDEX.md)与[21最新交付](21_DELIVERY_20261205.md)。本页保留多批要求的归并，动态数与最新问题以21为准。此前各批交付见[17](17_CURRENT_DELIVERY_20261204.md)和[交卡前清单](archive/14_REQUEST_AUDIT_before_visual_priority_20261204.md)。

最新追问的简短回答：当前是统一pipeline＋少量有证据的任务适配＋逐条轨迹模型判断。共享程序批量读数据／取帧／投影／绘图；任务适配只提供固定桶口、面包锅分段等确定部分；模型选择当前对象、动作臂、语义和缺功能点时的原图部位。服务器逐条模型回合会看原图和实际overlay，外层当前Codex实际审图、反馈corner case、改共享代码／单例标签，再批处理受影响数据和重建joint。完整流程与代码证据在[31](31_PIPELINE_REVIEW_LOOP.md)，无需把50任务写成50份固定坐标脚本。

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
| 展开训练样例、每任务不止一条、多帧一眼扫过 | 已改50任务×3条轨迹：首条／执行差异／固定随机；每条4–9帧并排，原图/标记图可切，点标题看细指令与数值 |
| 全50任务都具备接口，非抓放怎么处理 | 2500局旧初标齐，当前按高层操作源／目标和细语言修订v4；逐任务约定见[26](26_TASK_POINT_CONTRACTS.md)，全量仍在队列 |
| 标注有没有Codex，在哪里、模型与额度 | 服务器SDK逐局独立调用模型，与桌面同账号；初标曾用Sol，历史集中复核Terra/high，当前常规Luna/Terra medium；当前聊天负责开发／外层实际审图。[24](24_CODEX_QUOTA_AND_MODEL_CHOICES.md) |
| 看实际标注过程、检查corner case | 历史213候选复查不作为最新验收；本轮看50任务各3条，v4模型134→144后再次看图仍发现问题，反馈并继续重标。原图＋overlay给reviewer，外层再看实际图。[31](31_PIPELINE_REVIEW_LOOP.md) |
| 是否先为每任务写代码再批处理，pipeline是什么形态 | 统一读数据／事件／投影／renderer／保存代码；只给固定几何、真实串行分段等加小适配，不写50套硬编码坐标。每episode模型判断动作臂、当前语义及可见部位，批量队列共用入口。[31](31_PIPELINE_REVIEW_LOOP.md) |
| 仿真API与模型各做什么，初标和复核有什么区别 | API／真实日志提供几何和动作，模型选point_id；无合适功能点时模型选真实原图部位。旧初标给阶段／语言／初始点，本轮v4修语义、生命周期、位置和必要边界，不改原动作。[22](22_POINT_SEMANTICS_AND_REVIEW.md) |
| 外层agent迭代、版本、原标签和重建 | 当前Codex看新图→按task/episode/frame反馈→单例补帧或共性修代码→批量重跑→重画再看；before备份、v4/render_review版本保留，旧joint需按新标签重建。[31](31_PIPELINE_REVIEW_LOOP.md) |
| 剩余550局全部再处理 | 已分组重试、补帧，2500/2500标签完成；质量复查单独计数 |
| sudo全局看看别人是否用我们Codex | 已检查进程、个人目录和活动SDK临时目录；其他当前登录账号不同，无其他进程用我方CODEX_HOME；700/600权限。[17第2节](17_CURRENT_DELIVERY_20261204.md#2-到底是哪里的-codex谁付额度) |
| 恢复依据、pipeline、一两条样例 | 真实失败→前缀重放→程序调试→成功段已产出；锤子与滚筒v4共2183帧joint构建／原loader CPU读取通过，原state/action14和双腕不变；早期受控掉落只作历史调试样例。[31](31_PIPELINE_REVIEW_LOOP.md) |
| 自然成功是否有用 | 保留并同法标注；原按铃120动作、堆三块456动作已过loader，新采成功继续增加 |
| 各任务几十条/64条，复用并行与batch，多久 | 50×64队列、每卡常驻模型；自然16／恢复10环境，取图复用、跨task全局两phase均已运行。当前吞吐、剩余时间与各任务成功/失败分项见[21](21_DELIVERY_20261205.md)及本地status页 |
| 锤子标工具还是EEF，多找依据 | 已对照GR00T2、MOKA、KETO、FUNCTO、ReKep、UniAff：抓柄／锤头功能部位／红块目标分清；当前抓柄圆＋红块目标十字＋细语言。[18](18_ANNOTATION_METHOD_AND_TOOL_POINTS.md) |
| 倒入大桶不对、自己检查特殊情况 | 历史任务修订未解决高层语义；本轮已读真实mesh，倒桶／瓶子入桶用固定接收桶口，不用倾倒TCP；新v4图继续核验，原标签／来源保留。[29](29_TASK_GOAL_REVISION_1205.md) |
| 少占C盘，维护标注方法与corner case文档 | 新预览缓存E:/robotwin-review-20261204，大数据/权重在服务器；18维护方法/依据/纠正，源码与轻量证据推原大仓 |
| 训练更新什么、参数依据、batch含义及其他模型 | [09完整说明](09_TRAINING_AND_MULTITASK.md)：全参数flow-matching、Sidney优化、FSDP、micro/累积/global/环境区别、原论文配置 |
| 更大batch、显存和利用率、暂定32 | B16/32/64真实更新已测，B32吞吐31.11窗口/秒、68.8GiB、约91%；已采用两卡micro16/累积1、50k |
| 针对RoboTwin50多任务找共识 | Sidney、Motus、StarVLA、TurboVLA原作者配方对照；一个模型联合、统一动作合同、逐任务评价，batch依硬件测。[09](09_TRAINING_AND_MULTITASK.md) |
| GRPO长等待，识别错误自动重启 | 原owner每5秒检测supervisor退出、归档崩溃日志、按原清理与完整检查点续训；CPU检查通过。[13](13_OPERATION_AND_RECOVERY.md) |
| FP32具体改什么、依据、从头且其他不变 | 已从原始权重重启；主参数/AdamFP32，主要计算仍BF16，冻结VLM不改。CP1更新和CP2恢复验收；当前完整CP47 |
| GRPO曲线、历史实验、原因、256→512 | 新图至CP47、独评至CP40；逐局定位后两瓶、KL/梯度、阶段用时归因；六版历史及原论文复读，未擅改512。[17第6节](17_CURRENT_DELIVERY_20261204.md#6-grpo-为什么下降本轮找到什么) |
| 文档里有什么，GRPO回到最简单终点奖励 | 主线在聊天直接解释；新方案FP32＋完整成败1/0、去阶段与时间、其余保持，从原权重开始。61.6%组有成败混合信号；已排到视觉SFT与50任务评价之后，尚未开新GRPO。[19](19_GRPO_TERMINAL_REWARD_REVIEW.md) |
| 5/6先质量遵循，再GRPO | 已实际交卡，数据/恢复/SFT优先；旧GRPO检查点与保护权重保留 |
| 网页不要登录、轻量东西自动上云、记忆教训 | 用户再次纠正后明确为本地HTML＋localhost，任务分页/多帧并排；已更正全局记忆更新条、AGENTS、项目上下文与交接，明确替代旧的聊天内嵌偏好；轻量代码证据照常进大仓 |
| 完整数据集Release | 完整joint构建/复查后打包；当前还没有完整新数据集，继续准备，不重复索取已有发布授权 |

**仍需产出：** 全2500条v4完成与实际质量修订、3200回合采集及后续恢复标签、完整joint、一次正式SFT、50任务训练前后结果。已完成的是旧初标、当前共享代码检查和两条恢复样例数据链；不把样例loader通过写成正式训练已完成。终点GRPO继续排在视觉主线之后。
