# 从最初请求到本轮：逐项交付核对

12月4日的新批注逐项交付见[15：网页样例、标注流程/重处理、50局方案、FP32依据、GRPO曲线与云端交付](15_REVIEW_DELIVERY_20261204.md)。完整数据集Release等待用户确认处理完成；轻量源码/样例的云端同步已获明确授权。

最新并行采集批注见[16：复用旧64环境和π0.5批量推理](16_PARALLEL_COLLECTION.md)。已查清B=1适配、RPC写锁、单任务VectorEnv三处；新增合批服务尚未接通，2500回合是待短测后启用的候选，未称作已经并行采集。

更新至2026-12-04。阅读入口只保留三处：[04总览](04_BASELINE_AND_ENGINEERING_TREE.md)、[11实际图与样本](11_INPUT_OUTPUT_EXAMPLES.md)、[09训练与batch](09_TRAINING_AND_MULTITASK.md)。本页用于核对有没有漏项，不替代总览。

## 上轮具体漏了什么，这轮怎样改

上轮按局部功能推进，没有按原始请求逐项核对交付；同时把path-v3训练样例、在线双点和恢复双点并列成“当前主线”，导致表达不统一。batch只解释了本项目数值，未交付其他模型的系统对照；全量prepare已接续，但真实语义标注没有完成。

本轮已统一当前代码、训练小样本、恢复sidecar、旧/新RPent提示词和文档：GR00T2式抓取圆点/释放十字，不加线；保留新增语言。旧图和旧版说明归历史。全50分别报告源数据、准备、语义标签、joint、训练五种进度。

## 原始目标与开发要求

| 请求 | 实际产物/回应 | 当前状态 |
|---|---|---|
| 两份杂乱材料提取、回忆旧链、维护上下文 | [01原材料提取](01_USER_IDEAS.md)、[02旧工程](02_EXISTING_STACK.md)；原文作为研究材料，执行范围以聊天为准 | 已交付 |
| 干净agent＋VLA baseline，按树组织 | [04](04_BASELINE_AND_ENGINEERING_TREE.md)：推理→数据→一次SFT→评价，监视/恢复/定位挂支路 | 已统一 |
| 各粒度参考相关工作，不自创方法配方 | [08来源矩阵](08_RECIPE_SOURCE_MATRIX.md)逐项对应；G.2接口、Sidney训练、RACER语言、VP-VLA标注、CaM监视、Agentic-Teacher恢复 | 已交付，具体工程参数另标 |
| 最新RPent和架构说明 | [02](02_EXISTING_STACK.md)、[10](10_AGENT_TOOLS_AND_RECOVERY.md)；旧链运行起点与新版分别在同一大仓的独立分支 | 已接相同接口，旧链有实际GPU回合 |
| 用当前Codex接agent | 官方SDK/app-server沿已认证入口；真实Codex看图、选点、注册monitor并执行成功 | 已跑通 |
| 在线短测最优先，正式SFT在GRPO后 | 队列只保留sidney_visual，等待GRPO300及完整joint，随后原EXPO/RLT | 已保留，无额外语言组 |
| 源码、轻量结果推原大仓 | 三个原分支继续发布；完整权重、回放与凭据不进入载荷 | 本轮继续同一目标 |

## 04文档十五处批注逐项对应

| 原批注 | 交付位置与本轮状态 |
|---|---|
| 1：训练实现、参数依据 | [09第5节](09_TRAINING_AND_MULTITASK.md#5-本次sft究竟训练什么)：更新对象、flow matching、LR/日程、精度、保存；来自Sidney原配置与现有RLinf实现 |
| 2：B1/B2/C是什么、为什么不现在做 | [04树](04_BASELINE_AND_ENGINEERING_TREE.md)：常驻monitor和一条恢复已实做；SAM可选工具，路径/mask按最新要求暂缓 |
| 3：多任务SFT/评估、是否重采 | [12](12_ROBOTWIN50_DATA_AND_LABELS.md)：全部50×50局成功动作复用，补语言/视觉；评价同一模型逐任务；新增恢复行为才新采 |
| 4、10：G.2是什么 | [04第3节](04_BASELINE_AND_ENGINEERING_TREE.md#3-数据一条真实轨迹如何变成增强样本)：GR00T2白皮书Agentic Manipulation附录，不是独立模型 |
| 5：A4是什么 | 当前只保留SFT前/后同接口评价；没有θL、θV两次训练。正式权重未产生，完整评价待训练后 |
| 6：监视如何做 | [10 B1](10_AGENT_TOOLS_AND_RECOVERY.md)：agent写常驻函数，VLA持续执行，函数触发才召回；不是每H50请求agent |
| 7：恢复怎么做、有没有一条标好 | [11第4节](11_INPUT_OUTPUT_EXAMPLES.md#4-恢复采集与标注样例受控掉落后重新抓放)：100前缀＋10扰动＋1193教师动作，成功；teacher语言/点/真实动作/loader均已交付。此条用于检查流程，后续从自然失败采集 |
| 8：SAM作为agent或监视工具 | [10 C1](10_AGENT_TOOLS_AND_RECOVERY.md)：ground_head已接可选工具，SAM客户端有文字/点→mask接口；分割服务与在线像素监视尚未实测 |
| 9：path/mask打算怎么做 | 路径是中间运动位置，mask是目标区域；来源保留于08。按最新要求当前不加线，主入口停用path schema，旧实现归历史 |
| 11：看推理输入输出 | [11第1、5节](11_INPUT_OUTPUT_EXAMPLES.md)：实际标记图、文字、state/action接口、工具返回和monitor程序；JSON可展开 |
| 12：抽训练轨迹、图、构造方式 | [11第2、3节](11_INPUT_OUTPUT_EXAMPLES.md)：A2B三段与stack2两段，新点式图、具体指令和数值；原动作保持 |
| 13：micro/global/并行/显存、实测 | [09第1–4节](09_TRAINING_AND_MULTITASK.md)：公式与影响，micro与global均已实测；用户已选global32、每卡16、累积1 |
| 14：只要一种SFT、语言增量合并 | 一份数据每帧同时增加细语言和视觉，不删细语言；2500局四路后台标注进行中。只训练sidney_visual |
| 15：恢复/增强按论文怎么实现 | [10](10_AGENT_TOOLS_AND_RECOVERY.md)、[07](07_RECOVERY_SANDBOX_PLAN.md)：实际介入、重放、程序修正、成功轨迹、动作记录、统一标注/导出；本轮已有受控恢复实样 |

## 后续纠正与最新批注

| 用户纠正/追问 | 本轮实际回应 |
|---|---|
| 要50任务，不只是stack2/3 | 50任务2500局全部prepare完成；四路Codex实际读图、补帧、逐局落标签。完整joint与50任务效果待完成，见[12](12_ROBOTWIN50_DATA_AND_LABELS.md) |
| 标记太小，要看GR00T2 | 使用disc/plus、臂颜色与黑边，尺寸参照原Figure8可见比例；真实224图和当前样例见[11](11_INPUT_OUTPUT_EXAMPLES.md) |
| 视觉语言增量合并，不是砍语言 | 新样例包含Task goal＋Current instruction及同式点标记；保留全部原动作，已通过原loader |
| 常驻函数触发召回agent | 真实Codex已写函数，146动作/3块后开爪召回；程序、工具输入输出已交付 |
| 恢复采集广泛找依据、做1–2条 | Agentic-Teacher/RACER/LIBERO-RECOVER原文细项已整理；一条受控扰动样例已验收；全50自然采集/失败选帧/程序纠正已实现并排队，先执行两局在线小测 |
| GRPO错误识别、外层自动重启 | 原owner每5秒识别已有supervisor退出，归档失败日志，走原清理和完整checkpoint续训；原长等待问题已处理。底层-11原因继续由日志定位，见[13](13_OPERATION_AND_RECOVERY.md) |
| batch16依据、其他模型、全面理解 | [09](09_TRAINING_AND_MULTITASK.md)已补公式、样本单位、噪声/LR/步数/数据相关性/显存/并行关系，原OpenPI、GR00T2、HINT、OpenVLA/OFT、Octo、Diffusion Policy原始配方表 |
| 数据格式统一GR00T2、先不加线 | 共用gr00t2-points-v1、同一renderer与agent提示；重建464帧样例，归一1193帧恢复sidecar；两套RPent适配检查通过 |

## 明确未完成，下一步接着做

1. **全量真实语义标注完成**。四路批处理执行器已运行，使用真实多视角图与固定源码；对仍不清楚的边界保留未完成状态，后续重试。
2. **非抓放语义逐任务落地**：用户已批准操作/接触圆点；按铃、开盖标签和417帧联合样例通过原loader，其他任务随全量标注推进。
3. **完整joint→正式一次SFT→50任务前后评价**：依赖标签齐和GRPO300；目前没有更新模型“已经更听标记”的结果。
4. **自然失败自动恢复实测与SAM在线分割/图像监视**：前者已接队列，后者仍按真实失败需要接入；当前可看的恢复案例仍是受控样例。

当前工作优先顺序见[04最后一节](04_BASELINE_AND_ENGINEERING_TREE.md#5-接下来按什么顺序)。仍只有一个视觉＋语言SFT训练组。

## 12月3日晚新批注

| 请求 | 处理 |
|---|---|
| 恢复从真实推理失败采集 | [11第4节](11_INPUT_OUTPUT_EXAMPLES.md#4-恢复采集与标注样例受控掉落后重新抓放)和[10](10_AGENT_TOOLS_AND_RECOVERY.md)已明确：主动掉落保留为采集/标签检查样例；后续自然失败→前缀重放→程序纠正，不传perturbation脚本 |
| 先多次推理看失败，再写监视 | [11第5节](11_INPUT_OUTPUT_EXAMPLES.md#5-推理中的监视函数实际做了什么)已改顺序：多次实际回合→失败与观测条件→对应函数→回看成功/失败片段；现有开爪示例只说明接口已通 |
| baseline到底完成多少 | [04页首](04_BASELINE_AND_ENGINEERING_TREE.md)增加三行进度表：推理、小样本训练链已通；50任务标签/完整joint/正式SFT及前后评价待完成 |
| 找π0.5及其他模型的50任务联合配方 | [09第3节](09_TRAINING_AND_MULTITASK.md#3-其他模型怎么设看训练阶段和口径)：Sidney、Motus π0.5、StarVLA、TurboVLA，明确clean2500与clean+randomized27500、global与每卡口径 |
| 更大batch显存/利用率短测、刷新GRPO曲线 | B16/32/64各4次真实更新，B32最快31.11窗口/秒、整卡68.8GiB、活跃率约91%；已交回GRPO并确认完整CP147，曲线更新至149轮。详见[09](09_TRAINING_AND_MULTITASK.md)与[13](13_OPERATION_AND_RECOVERY.md) |

| GRPO效果不佳、历史尝试、广泛查资料、256→512讨论 | 已核查真实CP148更新精度、145轮逐局阶段记录、六版历史；512保留128并发、增加两波，actor global3584→7168以保留每轮两次更新；正式未改。[诊断](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/4a1bf76afbed75ea2a0181ca6738e698b2df0e46/experiments/dojo-bottle-stage-grpo/process-scaling/dec03/README.md) |

## 最新确认：同一数据、一次训练、可接续队列

| 用户最新要求 | 实际落实 |
|---|---|
| 应用FP32修复，从头训练，其他不改 | 新部署从原始Dojo权重启动；保留256/G8/噪声0.5/LR5e-6/奖励/每轮2次更新/300轮。首轮遇到Gemma激活dtype不匹配，已按原计算dtype补回转换；新检查点证据见[13](13_OPERATION_AND_RECOVERY.md) |
| SFT暂定32，解释50任务共识 | 正式config为global32、每卡16、累积1，50k更新；[09](09_TRAINING_AND_MULTITASK.md)对应Sidney模型/优化、StarVLA clean2500规模、Motus全50联合、Turbo任务均衡；不是通用batch数 |
| 全50自然成功/失败与恢复都处理 | 首批50任务×2采集seed按原任务预算；成功直接保留，真实失败选介入帧、重放前缀，Codex最多3次程序修正；只把原生成功轨迹合入训练 |
| 操作/接触点替代抓点，形式简单 | 共用圆点renderer与动作臂颜色；kind=contact；语言表达按压、旋转、抬起等，按铃/开盖实图见[11](11_INPUT_OUTPUT_EXAMPLES.md#6-操作接触点按铃与开盖) |
| 耗时标注/采集排队，成功是否有用 | CPU标注已后台运行；新GRPO300→采集/恢复→统一标注/合并→一次SFT→原EXPO/RLT。保留专家成功、自然成功、成功恢复三类来源，监督仍用实际动作 |

两局在线采集已完成：按铃120动作、堆三块456动作均原生成功；共576帧已补细语言/视觉点并通过原loader，分别为2段和7段。该批没有触发恢复分支。待逐局解决的是视觉边界不清与自然恢复能否成功；已完成项自动跳过，失败片段保留给下一轮修正，完整joint就绪才进入SFT。
