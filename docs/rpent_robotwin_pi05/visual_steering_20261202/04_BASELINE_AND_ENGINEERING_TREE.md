# Agent＋VLA：当前实现树与下一步

更新：2026-12-03。**主线固定为：Codex＋RPent＋RoboTwin 2.0＋现有多任务π0.5；一份同时增加细语言和视觉提示的数据，一次SFT。视觉先统一GR00T2抓取圆点／释放十字，不加线。**

只需先看本页和[11图文样例](11_INPUT_OUTPUT_EXAMPLES.md)；batch及全部训练参数见[09](09_TRAINING_AND_MULTITASK.md)。[14逐项核对](14_REQUEST_AUDIT.md)区分已交付、待完成和本轮纠正。

## 1. 实现树

```text
树干：同一视觉语言接口 → 一个π0.5 → 原RoboTwin动作与成功判定
├─ 推理：Codex看原图 → 当前子指令＋动作臂＋抓放点
│        → 固定绘图器标记头图 → π0.5输出H50 → 执行QPOS14
│  ├─ 常驻监视：Codex写函数 → VLA连续执行 → 函数触发才召回Codex
│  └─ 定位辅助：agent按需调用grounding；SAM可提供区域/点
├─ 数据：原50任务专家轨迹 → 语义分段 → 当前子指令＋真实事件点
│  └─ 恢复支路：失败/受控扰动 → 重放到介入状态 → 程序纠正 → 成功续段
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

坐标是各自原始头图像素。左臂洋红、右臂青色；抓取实心圆，释放加号十字，均加黑边。640×480用圆半径12、十字半长20、线宽7、黑边5；320×240按比例为6/10/4/3。样式与相对尺寸参照[GR00T2 Figure8及G.2](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102)，具体像素值为本项目选择。训练、在线、恢复共用一个renderer；新主入口拒绝路径格式，旧flat双点参数只为已有记录兼容。

π0.5收到**标记头图＋原双腕图＋state14＋上述文字**，按原H50/M10、absolute QPOS14、Sidney mean/std执行；内部padding32不改真实动作维数。

**常驻监视已经实际跑通。** Codex调用register_monitor写函数，一次run_monitored_policy内部连续跑VLA，每块后函数检查块内逐动作反馈；返回False就继续，不调用大模型，触发时才带新观测返回Codex。一次实际回合146动作/3块后因开爪触发并原生成功。监视机制直接参考[Code-as-Monitor](https://arxiv.org/html/2412.04455v2#S3.SS3)；释放/超时只是可编写的触发条件，不是监视机制的全部。

**当前遵循能力的实际现象：** 同初景、同一句“放到十字处”，只把释放十字从左改右，原模型两次都把肥皂放左。右侧标记未被遵循。首个RPC文字/state/腕图一致，仅头图880像素不同。[两次实际输入和结果](11_INPUT_OUTPUT_EXAMPLES.md#1-现在能不能跟标记走)

## 3. 数据：一条真实轨迹如何变成增强样本

**GR00T2的G.2是白皮书附录“Agentic Manipulation”，不是另一个模型。** 它提供当前子任务语言、真实抓放事件投影、抓取圆点/释放十字和动作臂颜色的依据。[pp102–104](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102)

1. 复用原canonical成功动作和三相机图；原HDF提供TCP、夹爪与相机标定。按原转换保持观测/state对应t、动作对应t+1。
2. 专家源码给出对象、动作臂和步骤候选；真实多视图、夹爪事件与状态落实语义边界。当前语言写具体对象、动作和目的地，进入逐帧task_index。
3. 从已核实的抓放事件取TCP，按**当前帧**相机投影；抓前显示下一抓取及其后释放，持物保持同一对，释放帧仍保留，之后清除或切下一对。语言从“接近抓取”切到“搬运放置”时，视觉点仍是同一对。
4. 保留原动作/state/腕图；只增加当前子指令、头图标记和可追溯sidecar。

例子：右臂把粉色小车放到手机左侧。0–58帧“接近并抓小车”，59–140帧“抬起并放到手机左侧”，141–152帧“保持夹爪打开”；前两段使用同一抓放点，最后一段不画点。两条新版联合样例合计464帧，已通过原OpenPI loader；state/action逐值保持。[逐帧图与JSON](11_INPUT_OUTPUT_EXAMPLES.md)

语言组织参考[RACER的Task goal＋Current instruction](https://arxiv.org/html/2409.14674v1#S3.SS3.SSS2)，专家程序/关键帧辅助标注参考[VP-VLA §3.3](https://arxiv.org/html/2603.22003v3#S3.SS3)。按压、开门等任务仍要根据真实语义标注；不能把闭爪都当成抓物体。当前点接口允许无真实抓放的片段event_points为空，保留具体语言；这类任务的视觉语义仍需补齐，是下一项数据设计工作。

**50任务当前进度：** 50个原包和2500局CPU准备全部完成、state对齐误差0；101局已有阶段标签（stack2/3共100局＋A2B一局），2399局已有真实关键帧请求、等待语义标注。完整joint尚未构建。[全50覆盖与流水线](12_ROBOTWIN50_DATA_AND_LABELS.md)

**恢复已有一条成功样例：** 重放100动作→主动开爪10动作→Codex程序纠正1193动作，原生成功；teacher段带纠正语言和同式抓放点，已过原loader。程序接管沿[Agentic-Teacher](https://arxiv.org/html/2611.17394v1)，受控扰动后专家纠正沿[RACER](https://arxiv.org/html/2409.14674v1#S3.SS2.SSS2)。这条是受控扰动恢复；自然失败的自动批量采集仍待接续。[实现和实际程序](10_AGENT_TOOLS_AND_RECOVERY.md)

## 4. 训练：保留一条主线

一次SFT联合更新视觉、语言和action expert，沿原OpenPI flow-matching loss；agent不参加反向传播。模型、归一化、LR日程和50k步预算主要沿[Sidney权重配方](https://huggingface.co/SidneyXie/pi05_robotwin/raw/main/train_config.json)，[HINT](https://github.com/robot-hint/HINT)提供π0.5全参数视觉提示适配参照。

两张H100物理5/6：**global16＝每卡8×2卡×累积1**，FULL_SHARD；AdamW峰值LR2.5e-5，warmup1k、cosine到30k降至2.5e-6；FP32主参数/BF16计算。固定global16实测micro1/2/4/8后选择8，平均0.6403秒/更新；batch来源、影响、其他模型及显存实测统一见[09](09_TRAINING_AND_MULTITASK.md)。

历史验收完成两步真实更新、完整保存、813个tensor精确重载；正式SFT尚未开始。只有完整50任务joint建成，且当前GRPO完成300轮，才启动sidney_visual；没有额外语言训练组。评价只沿同一接口比较训练前后，覆盖50任务。

## 5. 接下来按什么顺序

1. 当前接口已收敛：点样式、schema、阶段文字和恢复数据一致；新版样例与实际loader已验收。
2. 继续全50语义标注：先复用源码/实录可精确对齐的抓放步骤，再细看按压、开门、倾倒和双臂交接；补明确视觉语义后统一写回同一annotation目录。
3. 构建完整joint并用原loader读取；在线必要短测优先排卡。
4. GRPO300后做一次视觉＋语言SFT，再用同一agent链逐任务评价。原EXPO、RLT保持后续顺序。

当前源码与轻量证据发布到原大仓的[SFT分支](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202)、[旧RPent分支](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/rpent-visual-steering-20261202)、[最新RPent分支](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/rpent-latest-visual-steering-20261202)。运行与自动恢复见[13](13_OPERATION_AND_RECOVERY.md)。
