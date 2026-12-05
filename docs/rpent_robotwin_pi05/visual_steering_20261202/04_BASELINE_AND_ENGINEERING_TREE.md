> 12月5日更新：当前完整链见[23](23_DATA_AGENT_COLLECTION_AND_TRAINING.md)，点语义见[22](22_POINT_SEMANTICS_AND_REVIEW.md)，实测并发见[28](28_PARALLEL_MEMORY_AND_GEOMETRY.md)，现场数量见[21](21_DELIVERY_20261205.md)。下文保留早期接线/测量过程，旧并发、旧模型和旧采集数量不作为当前状态。

# Agent＋VLA：当前实现树与下一步

本轮更新：展示为[本地HTML](http://127.0.0.1:9045/?task=adjust_bottle)，50任务×3条、多帧并排；圆=操作对象/抓持部位，十字=到达/作用目标（不等于松手）。采集恢复每卡8环境，终点GRPO已排在视觉SFT和50任务评价之后。细节见[20](20_LOCAL_GALLERY_AND_COLLECTION.md)。

更新：2026-12-04。**主线固定为：Codex＋RPent＋RoboTwin 2.0＋现有多任务π0.5；一份同时增加细语言和视觉提示的数据，一次SFT。视觉统一圆点／释放十字，不加线。非抓放任务用同样的圆点表示操作／接触位置，方向由细语言表达。**

只需先看本页和[11图文样例](11_INPUT_OUTPUT_EXAMPLES.md)；batch及全部训练参数见[09](09_TRAINING_AND_MULTITASK.md)。[14逐项核对](14_REQUEST_AUDIT.md)区分已交付、待完成和本轮纠正。

本轮阅读入口：[17统一交付](17_CURRENT_DELIVERY_20261204.md)。包括可直接交互的50任务样例、Codex工作过程与账号隔离、标注复查、两卡采集实测、GRPO曲线和原因线索。

最新优先级已执行：GRPO在完整CP47交卡，5/6先做视觉语言数据与训练。共享批量策略服务已跑通；50任务各64次，共3200回合。每卡8环境出现取图竞争后改为2，完整成功持续产出。[并行实现与测量](16_PARALLEL_COLLECTION.md)

**当前进度：推理和小样本训练链已通，50任务完整baseline还在准备数据。**

| 部分 | 已经做到 | 还差什么 |
|---|---|---|
| 推理 | Codex给细指令/点→RPent→π0.5实际执行；常驻函数触发召回；已有一次右标记未被遵循的实例 | 多次真实推理，汇总实际失败，再补针对性监视 |
| 数据 | 50任务×50局标签已齐；候选复查继续；每任务3条、多帧并排样例；已修提锅接触点、倾倒参照语义 | 质量复查与joint；50任务自然成功/失败及agent恢复采集 |
| 训练/评价 | 两卡更新、存盘、重载已通；用户已选B32，每卡16、累积1 | 当前先完成采集/合并，再做一次SFT和50任务前后评价；之后续GRPO |

## 1. 实现树

```text
树干：同一视觉语言接口 → 一个π0.5 → 原RoboTwin动作与成功判定
├─ 推理：Codex看原图 → 当前子指令＋动作臂＋抓放／操作点
│        → 固定绘图器标记头图 → π0.5输出H50 → 执行QPOS14
│  ├─ 常驻监视：Codex写函数 → VLA连续执行 → 函数触发才召回Codex
│  └─ 定位辅助：agent按需调用grounding；SAM可提供区域/点
├─ 数据：原50任务专家轨迹 → 语义分段 → 当前子指令＋事件／接触点
│  ├─ 自然成功：保存实际图、状态、动作 → 同一种标注
│  └─ 自然失败：选介入帧 → 重放前缀 → 程序纠正 → 成功前缀＋恢复段
├─ 训练：上述语言和视觉增量进入同一份joint → 一次全参数SFT
└─ 评价：同一推理链比较SFT前后，逐任务记录目标遵循与任务成功

暂缓表达扩展：路径、mask、箭头；不混入当前点式接口。
```

## 2. 推理：谁负责什么

**RPent是agent与机器人之间的工具执行框架**：提供观察、原语、策略调用、执行捕获和结果返回。Codex负责看图、拆任务、给指令/目标和编写监视函数；π0.5把当下图像、状态、文字转成连续机器人动作。已有旧链保留为运行起点；最新版RPent沿独立分支接相同接口。[组件与源码](02_EXISTING_STACK.md)

Codex沿已验收的官方SDK/app-server及本机认证入口接入。当前实际使用gpt-6.1-sol；不用另造模型代理。SAM负责找物体区域，不负责绘图或决定任务；确定点以后，固定的本地绘图函数即可画圆点/十字。[工具实现](10_AGENT_TOOLS_AND_RECOVERY.md)

统一文字是 `Task goal: 原目标\nCurrent instruction: 当前子任务`；统一新视觉记录为：

```json
{
  "schema": "gr00t2-points-v1",
  "event_points": [
    {"arm": "left", "kind": "grasp", "uv": [174, 126]},
    {"arm": "left", "kind": "release", "uv": [110, 188]}
  ]
}
```

坐标是各自原始头图像素。左臂洋红、右臂青色；抓取实心圆，释放加号十字，均加黑边。640×480用圆半径12、十字半长20、线宽7、黑边5；320×240按比例为6/10/4/3。样式与相对尺寸参照[GR00T2 Figure8及G.2](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102)，具体像素值为本项目选择。按用户确认的扩展，`kind=contact`与抓点使用完全相同的圆，表示按压、开盖、转动等操作位置；参考[MOKA的功能/目标接触点](https://arxiv.org/abs/2403.03174)。训练、在线、恢复共用一个renderer。

π0.5收到**标记头图＋原双腕图＋state14＋上述文字**，按原H50/M10、absolute QPOS14、Sidney mean/std执行；内部padding32不改真实动作维数。

**常驻监视已经实际跑通。** Codex调用register_monitor写函数，一次run_monitored_policy内部连续跑VLA，每块后函数检查块内逐动作反馈；返回False就继续，不调用大模型，触发时才带新观测返回Codex。一次实际回合146动作/3块后因开爪触发并原生成功。监视机制直接参考[Code-as-Monitor](https://arxiv.org/html/2412.04455v2#S3.SS3)；释放/超时只是可编写的触发条件，不是监视机制的全部。

接下来先多次运行这条推理链、观察实际失败，再让Codex为常见失败写监视函数；用成功/失败片段看触发是否及时。开爪示例用于验证接口；目标放错需要位置观测，不能由开爪事件替代判断。

**当前遵循能力的实际现象：** 同初景、同一句“放到十字处”，只把释放十字从左改右，原模型两次都把肥皂放左。右侧标记未被遵循。首个RPC文字/state/腕图一致，仅头图880像素不同。[两次实际输入和结果](11_INPUT_OUTPUT_EXAMPLES.md#1-现在能不能跟标记走)

## 3. 数据：一条真实轨迹如何变成增强样本

**GR00T2的G.2是白皮书附录“Agentic Manipulation”，不是另一个模型。** 它提供当前子任务语言、真实抓放事件投影、抓取圆点/释放十字和动作臂颜色的依据。[pp102–104](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102)

1. 复用原canonical成功动作和三相机图；原HDF提供TCP、夹爪与相机标定。按原转换保持观测/state对应t、动作对应t+1。
2. 专家源码给出对象、动作臂和步骤候选；真实多视图、夹爪事件与状态落实语义边界。当前语言写具体对象、动作和目的地，进入逐帧task_index。
3. 从已核实的抓放事件取TCP，按**当前帧**相机投影；抓前显示下一抓取及其后释放，持物保持同一对，释放帧仍保留，之后清除或切下一对。语言从“接近抓取”切到“搬运放置”时，视觉点仍是同一对。
4. 保留原动作/state/腕图；只增加当前子指令、头图标记和可追溯sidecar。

例子：右臂把粉色小车放到手机左侧。0–58帧“接近并抓小车”，59–140帧“抬起并放到手机左侧”，141–152帧“保持夹爪打开”；前两段使用同一抓放点，最后一段不画点。两条新版联合样例合计464帧，已通过原OpenPI loader；state/action逐值保持。[逐帧图与JSON](11_INPUT_OUTPUT_EXAMPLES.md)

语言组织参考[RACER的Task goal＋Current instruction](https://arxiv.org/html/2409.14674v1#S3.SS3.SSS2)，专家程序/关键帧辅助标注参考[VP-VLA §3.3](https://arxiv.org/html/2603.22003v3#S3.SS3)。无抓取的按压不再硬套抓放事件：Codex在实际头图选接触位置，细语言分别写“对准铃顶”“向下按压”“向上撤离”。[按铃与开盖实样](11_INPUT_OUTPUT_EXAMPLES.md#6-操作接触点按铃与开盖)

**50任务当前进度：** 50个原包和2500局CPU准备完成、state对齐误差0。已启动四路Codex实际读图标注；每页4帧三视角，必要时请求更多真实帧，逐局保存标签并跳过已完成项。任务源码已全部缓存并核对固定SHA。完整joint在全量标注结束后构建。[全50覆盖与流水线](12_ROBOTWIN50_DATA_AND_LABELS.md)

**新增自然成功已实采：** 按铃120动作、堆三块456动作，均由原π0.5在agent细指令/标记下完成并通过原生判定。576帧分别补2段/7段细语言及同式点，均通过原loader；这批两局均成功，恢复分支由后续采集中的真实失败接续。[真实输入和训练标签](11_INPUT_OUTPUT_EXAMPLES.md#7-新采的一条自然成功按蓝色铃顶)

**恢复已有一条流程样例：** 重放100动作→主动开爪10动作→Codex程序纠正1193动作，原生成功；teacher段带纠正语言和同式抓放点，已过原loader。这条保留用于检查采集/标注。接下来沿[Agentic-Teacher](https://arxiv.org/html/2611.17394v1)，从多次真实推理的失败回合选介入位置、重放和程序纠正；不继续用主动造失败代替自然失败采集。本条受控扰动依据另见[RACER](https://arxiv.org/html/2409.14674v1#S3.SS2.SSS2)。[实现和实际程序](10_AGENT_TOOLS_AND_RECOVERY.md)

## 4. 训练：保留一条主线

一次SFT联合更新视觉、语言和action expert，沿原OpenPI flow-matching loss；agent不参加反向传播。模型、归一化、LR日程和50k步预算主要沿[Sidney权重配方](https://huggingface.co/SidneyXie/pi05_robotwin/raw/main/train_config.json)，[HINT](https://github.com/robot-hint/HINT)提供π0.5全参数视觉提示适配参照。

两张H100物理5/6，FULL_SHARD；AdamW峰值LR2.5e-5，warmup1k、cosine到30k降至2.5e-6；FP32主参数/BF16计算。**用户已选global32＝每卡16×2×累积1；保留50k更新和原LR日程，即160万个采样窗口。** B32实测31.11窗口/秒、每卡整卡峰值68.8GiB、GPU活跃率约91%；B64吞吐降至29.21窗口/秒。配置和实际compose均已更新。[配方依据与完整实测](09_TRAINING_AND_MULTITASK.md)

历史验收完成两步真实更新、完整保存、813个tensor精确重载；正式SFT尚未开始。完整50任务joint建成后启动sidney_visual；最新授权已将本主线放在GRPO之前；没有额外语言训练组。评价沿同一接口比较训练前后、覆盖50任务，固定另一个seed池，与已采集并用于训练的回合分开。

## 5. 接下来按什么顺序

1. **正在做：** CPU续标并复查操作点/阶段边界；5/6卡各8环境、每卡常驻模型，执行50×64自然回合。GRPO完整CP47已保留。
2. **采集与恢复：** 成功直接保留，真实失败由Codex选介入帧、重放并编写/调试恢复程序，每个入口最多3次候选。初始化失败和运行中断单独重试。
3. **汇合数据：** 专家成功＋自然成功＋成功恢复，统一细语言和圆/十字，形成一个joint。失败原片、程序和反馈留给失败分析及监视函数改进。
4. **一次SFT与评价：** global32、50k更新；同一模型逐任务比较训练前后。具体评价权重入口在新权重产生后接入，然后续GRPO及原EXPO/RLT队列。

采集与SFT沿原队列执行；成功rollout和恢复合并依据[Agentic-Teacher §3.3/附录A–C](https://arxiv.org/html/2611.17394v1)。自然恢复完成量以[17现场回执](17_CURRENT_DELIVERY_20261204.md)为准。

当前源码与轻量证据发布到原大仓的[SFT分支](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202)、[旧RPent分支](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/rpent-visual-steering-20261202)、[最新RPent分支](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/rpent-latest-visual-steering-20261202)。运行与自动恢复见[13](13_OPERATION_AND_RECOVERY.md)。
