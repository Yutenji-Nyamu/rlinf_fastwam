# Agent＋VLA 视觉指挥：实现树与当前选择

更新：2026-12-02。本文是唯一总览；逐项论文、源码依据查 [08 来源矩阵](08_RECIPE_SOURCE_MATRIX.md)，研究边界统一放在 [RESEARCH_CAVEATS](RESEARCH_CAVEATS.md)。

目标是让已有多任务 π0.5 真正利用 agent 指定的文字与视觉目标。先把接口接通，用同一批专家动作训练语言组／视觉组并比较；再依据实际失败，让 agent 写恢复程序补成功数据。高层负责“做什么、对哪里”，VLA 负责产生动作。

## 一棵依赖树

```text
树干：干净的 agent＋VLA baseline
├─ A1 真实闭环：agent看原图 → 子指令＋手臂＋抓放点
│              → 固定绘图 → π0.5 → RoboTwin执行 → 新观测
├─ A2 同轨迹数据：原生A2B左右各50局 → 专家事件/TCP投影
│              → raw与marked两视图，共用文字、状态、动作
├─ A3 两卡SFT：A2＋原Sidney权重 → θL、θV各自50k更新
└─ A4 对照：A1＋A3 → 训练前/后、语言/视觉 → 目标遵循与任务成功

后续分支：在树干之上逐项接入
├─ B1 G.2阶段重规划：释放／完成／超时 → agent更新下一步
├─ B2 Agentic-Teacher恢复：真实失败 → 重放前缀 → 写并调试恢复代码
│                         → 成功动作＋原前缀 → 同一种SFT
└─ C  定位与表达增强
   ├─ SAM/grounding：辅助定位与分割 → 仍接同一抓放点接口
   └─ path/mask：有对应动作数据后，再扩展视觉表达
```

## 每条分支采用什么、做到哪里

下表代码路径相对于 `exports/visual-steering-1202/`；标注“RPent”的路径位于对应 RPent checkout。

| 分支 | 来源与本轮选择 | 主要代码 | 当前状态 | 下一依赖 |
|---|---|---|---|---|
| A1 agent→VLA闭环 | 已跑通RPent链＋[G.2 pp.102–103](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102)的双点与文字接口；沿用Sidney | `inference/visual_guidance.py`、`inference/apply_latest_patch.py`、`inference/agent_smoke.py` | **真实agent单次闭环及实收数组验收通过** | 接步骤反馈与训练后对照 |
| A2 数据 | G.2逐臂抓放事件；[Action-Sketcher](https://arxiv.org/html/2601.01618v1)采用过A2B任务族；复用现有原生专家示教 | `data/build_visual_pair.py`、`data/relabel_g2.py` | **100局/14,800帧已生成；实际loader CPU验收** | 正式两组共用该配对数据 |
| A3 SFT | [Sidney整套配方](https://huggingface.co/SidneyXie/pi05_robotwin/raw/main/train_config.json)为主；[HINT](https://github.com/robot-hint/HINT)提供π0.5双卡全参数适配参照 | `training/config/sidney_sft_base.yaml`、`training/acceptance_driver.py` | **两步更新/存盘/813 tensors精确重载通过；队列已启用** | 当前GRPO达到300轮后顺序训练θL、θV |
| A4 对照 | G.2同数据语言/视觉训练与共享初景请求；HINT同初始化/优化的接口对照 | `training/config/sidney_language.yaml`、`training/config/sidney_visual.yaml`；推理沿A1 | **训练条件已固定；闭环对照后续** | θL/θV权重；复用场景恢复并独立指定目标侧，接共同初景评价 |
| B1 阶段重规划 | G.2 p.103：释放、完成检查、45秒触发agent；每步重给指令/抓放点 | 当前 `inference/pi05_latest.py`、`inference/agent_smoke.py` 为接入点 | **工具接口已验收；阶段循环后续** | 接释放与步骤完成反馈 |
| B2 恢复教师 | [Agentic-Teacher §3、附录A–D](https://arxiv.org/html/2611.17394v1)：前缀重放、程序修复、成功轨迹再训练 | RPent `robots/robotwin/primitives.py`；方案见[07](07_RECOVERY_SANDBOX_PLAN.md) | **原动作工具已有；恢复采集支路后续** | A4产生真实失败；确定介入状态并记录实际QPOS动作 |
| C1 SAM/grounding | RPent已有GroundingAgent与Sam3Client；HINT/VP-VLA提供分割指导参照 | RPent `components/models/molmo/grounding_agent.py`、`components/models/sam3/client.py` | **上游组件已有；本轮后续** | A1定位错误的实际案例，再接目标分割与点选择 |
| C2 path/mask | G.2 p.107早期路径接口、HINT mask、Action-Sketcher草图分别提供依据 | 复用 `inference/visual_guidance.py` 的入口；新增表达尚未实现 | **后续** | 明确新增表达所对应的数据标签、模型输入和动作监督 |

## 主干的输入与模型合同

Codex负责高层读图推理和生成工具调用；RPent通过现成SDK/app-server连接Codex、注册MCP工具，并管理观测、策略RPC与仿真执行生命周期。

Agent 输出 `(instruction, arm, grasp_uv, release_uv)`：完整当前子任务、实际动作臂、原头图像素坐标。固定工具在当前头图绘制抓取实心圆与释放十字，左臂洋红、右臂青色；双腕图保持原样。绘图代码以640×480为参照按分辨率比例绘制并取整，坐标属于各自原图。同一子步骤跨H50调用保留原抓放点，新建或修改子步骤时由agent重新给点。

π0.5继续使用 **Sidney多任务权重、三相机、absolute QPOS14、H50动作块、M10去噪、原mean/std和tokenizer、内部32维padding**。本轮改动是有效文字与标记头图进入策略，记录RPC实收输入和实际执行动作。原RPent接收端与RoboTwin执行接口继续复用。[实现说明](../../../exports/visual-steering-1202/inference/INFERENCE_DESIGN.md)

G.2的完整步骤包含手臂、抓放点与含动作臂的子指令；harness在释放、完成检查通过或45秒超时后再次查询agent，由agent决定前进、重做、重规划或结束。当前一次 `pi05_act` 执行指定动作块后返回新观测；完整阶段触发接在B1。正式对照前先用单次调用确认“agent给了什么、模型收了什么、机器人执行了什么”。

## 数据怎样构造

原生 `place_a2b_left/right` 各50局，任务是把A放到B左侧/右侧；原专家使用B附近的左右落点并调用已有抓放函数，沿用原成功判定。两任务的文字和轨迹取自现有canonical数据。

| 视图 | 头图 | 文字、状态、动作与双腕图 |
|---|---|---|
| L / raw | 原图 | 两组完全共用 |
| V / marked | 加本动作臂的抓放点 | 两组完全共用 |

抓放事件来自示教夹爪开合；0.5是本项目显式检测阈值。事件位置先按RoboTwin源码从EEF变成TCP：`p_tcp=p_eef+R(q_wxyz)·[0.12,0,0]`，再用**当前帧**相机内外参投影。canonical图/state对应native t，动作对应native t+1；相机投影采用与原转换器相同的整图resize。

抓前取下一抓/放，持物保留同一对；释放帧作为被标注动作端点仍保留该对，后续帧切下一对或去标记。这一离散边界沿本轮已生成版本。当前A2B覆盖单臂单次抓放；数据细节与来源在[数据说明](../../../exports/visual-steering-1202/data/README.md)。

[四帧输入样例](../../../exports/visual-steering-1202/public/data-example-left.jpg)：左列原图，右列标记图；依次为起始、抓取、释放、退回。物体移动后抓点留在原位置，退回帧去掉标记。

正式数据位于 `/data/chenyiteng/datasets/visual-steering-20261202/a2b-clean100/{raw,marked}`；原canonical与固定revision源包保留。

## 两卡训练的选择

训练目标沿原π0.5 flow-matching：专家动作块加噪，策略根据图像、状态和文字预测去噪速度，以MSE更新。高层agent不进入训练minibatch。

| 项目 | 本轮配置及依据 |
|---|---|
| 初始化/更新范围 | θL、θV均从相同Sidney原权重开始；视觉、语言与action expert全参数更新，沿Sidney与HINT的适配范围 |
| 步数/数据 | 每组50k更新，沿Sidney原配方；两组同100局、同顺序/文字/动作，仅输入头图分支不同 |
| 双卡batch | 物理5、6；global batch16，每卡microbatch1、梯度累计8次；FULL_SHARD |
| 数值精度 | FP32主参数与优化器，BF16计算；沿FSDP混合精度实现，原flow损失保持 |
| 优化日程 | AdamW，LR 2.5e-5，β(.9,.95)，eps1e-8，WD.01，clip1；warmup1k，cosine至30k后保持2.5e-6 |
| 模型/数据变换 | H50/M10、QPOS14 absolute、原mean/std；原Sidney数据接口与无图像增强 |
| 保存/恢复 | 沿原SFT runner；完整分片与full_weights落盘后登记完成点，从本组最近完整点续跑 |

两步验收执行正式配方的前两步，检查实际参数更新、存盘与重载；正式θL、θV顺序占用同一对卡，训练输出位于Data2的 `/data2/chenyiteng/visual-steering-20261202/`。[训练配置与实现依据](../../../exports/visual-steering-1202/training/README.md)

## 对照回答什么

| 条件 | 输入 | 要回答的问题 |
|---|---|---|
| θ₀＋L | 原权重、明确文字、原图 | 原模型语言条件表现 |
| θ₀＋V | 原权重、同类文字、标记图 | 未做视觉SFT时的接口响应 |
| θL＋L | 语言SFT、文字、原图 | 等数据普通SFT的效果 |
| θV＋V | 视觉SFT、文字、标记图 | 增加视觉条件训练后的效果 |

θL/θV共享初始化、动作监督和训练预算。评价观察目标选择/目标侧遵循与任务成功；共享初景的成对请求沿G.2协议接入。训练对照先固定；场景恢复与完整评价接在权重和真实agent闭环之后。

## 恢复与增强分支的取舍

恢复主干采用Agentic-Teacher：从当前策略实际失败选择阶段入口或failure window，重放原动作前缀；agent调用已有几何primitive，写程序、执行、看反馈再修改。只把实际成功恢复段及其原前缀整理成动作监督，并与同批成功rollout合并继续SFT。恢复数据的视觉标签复用A2；场景与介入状态随真实失败确定。[细项原文对应](08_RECIPE_SOURCE_MATRIX.md#8-agentic-teacher-恢复数据的细项依据)

SAM/grounding负责找对象、分割与候选坐标，固定绘图器负责把已确定的点叠到头图，这是定位和渲染两层。SAM先作为点定位增强；path/mask另需匹配数据。它们接在双点baseline之后，按实际错误选择，主干保持同一接口、动作合同和训练目标。

## 当前状态与执行顺序

- **数据完成：**100局、14,800帧raw/marked已经生成；真实OpenPI loader已在CPU读取TCP样本，三相机、H50、原统计对齐。
- **推理验收：**真实Codex `gpt-6.1-sol / xhigh`经原生SDK看图选点，调用一次`pi05_act`执行50动作后finish；模型实收文字/头图核对通过，双腕与state不变。本次单调用的`native_success=false`。[实收标记头图](../../../exports/visual-steering-1202/public/agent-policy-head.png) · [轻量回执](../../../exports/visual-steering-1202/public/agent-wiring-evidence.json)
- **SFT验收：**物理5/6卡完成两次更新，loss为0.0234/0.0259；视觉、语言、action expert及其余参数四类均测得非零变化。CP2合并权重与两份分片共82,869,289,080字节，namespace清理完成；CPU重载813个tensor与保存值逐项精确一致。[更新/存盘](../../../exports/visual-steering-1202/public/sft-acceptance.json) · [精确重载](../../../exports/visual-steering-1202/public/checkpoint-reload.json)
- **代码验收/发布：**旧RPent接口33项、新版106项通过，route无critical/major；训练源码与本总览已推到[同一大仓的SFT分支](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202)；两RPent分支提交为`a7ff503e73a9`/`b5a9ab356a8c`。[完整提交回执](../../../exports/visual-steering-1202/public/published-rpent.json)
- **执行状态：**GRPO已从CP87接回并完整存下新CP88；正式队列于23:46:30启用，waiter PID 729845保持不变，SFT尚未开始。顺序为GRPO到300轮 → θL 50k → θV 50k → 原EXPO → RLT，共享Ray保留。[排队回执](../../../exports/visual-steering-1202/public/formal-queue-armed.json)

在线验收和[GRPO续训回执](../../../exports/visual-steering-1202/public/grpo-return.json)已齐。接下来沿已启用队列完成两组训练，再做A4对照。细节证据按需查08，现有工程定位查[02](02_EXISTING_STACK.md)，恢复方案查[07](07_RECOVERY_SANDBOX_PLAN.md)。
