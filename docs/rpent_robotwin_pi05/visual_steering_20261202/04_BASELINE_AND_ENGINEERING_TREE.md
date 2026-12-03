# Agent＋VLA：实现树与当前选择

更新：2026-12-03。先看 [真实推理与训练样例](11_INPUT_OUTPUT_EXAMPLES.md)，参数与多任务扩展看 [训练说明](09_TRAINING_AND_MULTITASK.md)，逐项原文见 [来源矩阵](08_RECIPE_SOURCE_MATRIX.md)。

目标：让同一个π0.5在 **RoboTwin全部50任务** 上遵循agent给出的当前语言指令与视觉提示。把原示教补成 **一份同时含新语言、新视觉标签的数据，做一次SFT**；原模型与更新模型沿同一推理链评价。实际队列只有 `sidney_visual`。

## 实现是一棵树

```text
树干：现有Sidney多任务π0.5＋RPent＋RoboTwin 2.0
├─ A1 推理：Codex看原图 → 子指令/动作臂/点或路径 → 标记头图 → VLA动作
│  ├─ B1 常驻监视：Codex写monitor → VLA持续执行 → 函数触发才召回Codex
│  └─ C1 定位工具：grounding找点；需要物体轮廓时调用SAM
├─ A2 数据：50任务原专家轨迹 → 当前子指令＋同段视觉提示＋原动作
│  ├─ 视觉：抓放点／有序TCP路径，支持双臂；训练推理共用绘图器
│  ├─ 语言：专家阶段顺序＋真实多视图/夹爪事件 → 对象/动作/关系/动作臂
│  └─ B2 恢复：实际失败或明确受控扰动 → 当前状态 → agent修复 → 成功动作
├─ A3 一次视觉＋语言SFT：原Sidney初始化，全参数更新
└─ A4 评价：训练前/后，检查目标遵循、阶段完成和原生任务成功

定位增强：grounding/SAM为agent或监视函数提供点、框、轮廓
mask表达：已有分割标注时接入；普通点/路径接口无需先启动SAM
```

常驻监视和一条受控恢复样例已验收；下一步完成全50任务数据与标注，正式SFT同时等待完整joint和GRPO到300轮。旧A2B100局只用于调通与短测，正式数据入口已改为50任务joint。

## 每层参考什么、实际做什么

**G.2是NVIDIA《GR00T 2》白皮书的附录G.2，讨论Agentic Manipulation；不是模型或独立组件。** [原文pp.102–107](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102)。

| 分支 | 做法与依据 | 本项目实现和状态 |
|---|---|---|
| A1视觉指挥 | G.2：动作臂、抓取圆点、释放十字、当前子任务语言；RPent承接工具与执行 | `inference/visual_guidance.py`；原任务147动作成功；同图同文改十字后仍两次放左，右侧标记未遵循；新版加粗图已过实际224预处理 |
| A2数据 | G.2视觉投影；VP-VLA专家程序辅助分段；RACER任务目标＋当前细指令 | `data/robotwin50_*.py`；50任务源包已齐，全量关键帧准备中；两条联合样例已通过原loader，下一步补全逐局语义标签 |
| A3 SFT | 基座与配方沿[Sidney](https://huggingface.co/SidneyXie/pi05_robotwin/raw/main/train_config.json)；[HINT](https://github.com/robot-hint/HINT)参照π0.5全参数、双卡适配 | `training/`；两步更新/存盘/813个tensor精确重载已通；正式仅一组 |
| A4评价 | G.2同初景不同目标请求检查指令遵循；本轮只比较SFT前后 | 沿A1执行，记录实际目标/落点/原生成功；同seed的left/right任务并不自动同初景 |
| B1常驻监视 | CaM程序监视思路；G.2释放/完成/超时仅作为可选函数示例 | 真实Codex已自己写并注册函数，一次`run_monitored_policy`执行146动作/3块，开爪触发才返回agent，原生成功 |
| B2恢复教师 | [Agentic-Teacher §3、附录A–D](https://arxiv.org/html/2611.17394v1)的程序修复；RACER的受控扰动后纠正 | 已完成100动作前缀＋提前开爪10动作＋1193动作教师续段，原生成功；teacher-only带纠正文字/抓放点的LeRobot数据通过原loader |
| C1定位/分割 | RPent已有GroundingAgent、Sam3Client；HINT用grounding框初始化SAM2.1并跟踪 | `ground_head(query)`已接可选工具，返回原头图像素点；固定绘图器再画标记 |
| C2路径/区域 | G.2 p.107早期仿真接口有时间着色EEF路径；[Action-Sketcher](https://arxiv.org/html/2601.01618v1)用动作草图；HINT用mask及attention bias | path取示教TCP序列；mask取对象分割。分别实施，贴mask不等同完整HINT |

代码路径相对 `exports/visual-steering-1202/`。细节和恢复样本状态见 [工具与恢复说明](10_AGENT_TOOLS_AND_RECOVERY.md)。

## 一次推理传什么

RPent是工具执行框架：Codex看相机图、推理并调用工具，RPent管理策略RPC、仿真、返回图和执行日志。Codex沿已跑通的官方SDK/app-server和本机账号认证接入。

实际工具输入为 `instruction＋guidance`。点提示用 `arm/grasp/release`，例如“用左臂把蓝色洗手皂移到绿色玩具车左边”，抓点`[174,126]`、放点`[110,188]`；新路径接口用 `robotwin50-guidance-v1` 的 `paths/event_points`，两者接同一绘图器。绘图器只修改头图：左臂洋红、右臂青色，抓取画圆点、释放画十字；双腕原样。坐标为原图像素，图案尺寸随分辨率缩放。

π0.5接收**标记头图＋双腕图＋14维状态＋当前文字**，输出H50动作块，RoboTwin执行后返回新图和状态。仍用原Sidney权重、M10去噪、absolute QPOS14、原mean/std、内部32维padding。同一子任务跨动作块保留原抓放点，新子任务或修正目标由agent重给。

agent先调用 `register_monitor(code)`，注册自己编写的 `monitor(ctx)`；随后一次 `run_monitored_policy` 在工具内部连续执行原H50策略。函数可看逐动作夹爪/状态，也可按需看当前头图，保留局部memory。返回False继续VLA；返回触发理由才把新图交回agent。释放监视只是一个可替换的例子。原生终止也正常结束执行。

已有原任务文字＋旧小标记连续执行147动作、`native_success=true`。随后采用新加粗标记，固定同初景、同一句“放到十字处”，只把释放十字`[110,188]`改为`[230,188]`：两次均执行147动作，肥皂都在车左侧；右侧标记未被遵循。首个实际RPC的文字、state、腕图一致，头图改变880像素。看 [两次输入与最终图](11_INPUT_OUTPUT_EXAMPLES.md)。

## 数据与语言怎样标

已有50任务各50局canonical专家动作。恢复固定版本原生包以取得相机内外参、末端/夹爪状态；保留三相机、状态、动作和原任务文字，新增当前子指令与视觉标签。下述A2B100是已跑通的投影起点：

1. 从夹爪开合找抓取/释放事件；阈值0.5是本项目实现设置。
2. 按机器人源码EEF转TCP：`p_tcp=p_eef+R(q_wxyz)·[0.12,0,0]`，再用当前帧相机内外参投影。
3. 抓前标下一对抓放点；持物保留该对；释放事件帧仍保留，后续帧去掉或切下一对。canonical图/state对应native t，动作对应t+1，100局对齐已通过。
4. 旧A2B100只保留原整任务文字。新joint样例增加真实阶段文字：例如“右臂接近并抓粉色小车”→“把小车放到金属手机左侧”→“保持右夹爪张开”。训练字符串是 `Task goal: 原目标\nCurrent instruction: 当前子指令`；段界、证据帧与来源随样本保存。

多步骤任务按G.2补“当前要完成的动作＋对象＋位置＋动作臂”，文字范围对齐对应示教片段；先复用原专家阶段和对象元数据，再补缺失标注。不把“抓/放”两个词机械替换整条指令。[多任务扩展](09_TRAINING_AND_MULTITASK.md)。

正式数据目标：`/data2/chenyiteng/visual-steering-20261203/robotwin50/joint`。只有50任务×50局且语言标注齐备才写 `BUILD_COMPLETE.json`，正式队列等待这个产物。50任务的覆盖、表达与采集入口见 [12](12_ROBOTWIN50_DATA_AND_LABELS.md)。

## 两卡训练：来源与含义

沿原π0.5 flow-matching：专家动作块加噪，模型结合图像、状态、文字预测去噪速度，用MSE更新视觉、语言、action expert全部参数；agent不参加反向传播。

| 项目 | 配置、含义与来源 |
|---|---|
| 预算 | 单次50k沿Sidney配方；这是基座配方起点，G.2原文用20k |
| global batch16 | 每次optimizer更新合计16个样本；Sidney公开batch_size=16，本项目将其落实为global16 |
| microbatch/累计 | 正式选每卡8×2卡×累计1=16；实测1/2/4/8平均更新4.67/2.08/1.13/0.6403秒；原acceptance保留每卡1 |
| FULL_SHARD | 两卡分摊参数、梯度、优化器状态，共同训练一个模型 |
| 精度 | FP32主参数/优化器，BF16计算；已通过更新与保存重载 |
| 优化器 | AdamW，LR2.5e-5，β(.9,.95)，eps1e-8，WD.01，clip1；来自Sidney |
| 日程 | warmup1k，cosine到30k，之后维持2.5e-6；seed1000 |
| 保存 | 原RLinf SFT runner，完整保存恢复，正式输出在本人Data2 |

增大microbatch提高单次前反向并行样本数与显存需求、减少累计次数；保持global16不改每次更新样本量。是否更快以实际步时/显存决定，见 [09](09_TRAINING_AND_MULTITASK.md)。

## 执行顺序

**在线短测优先 → 当前GRPO完成300轮 → 一次视觉＋语言SFT → 原EXPO → RLT。** 队列已取消 `sidney_language`，只留 `sidney_visual`。

本轮持续更新GRPO恢复、microbatch测量、连续推理和恢复样本，分别从 [样例页](11_INPUT_OUTPUT_EXAMPLES.md)、[训练页](09_TRAINING_AND_MULTITASK.md)、[工具页](10_AGENT_TOOLS_AND_RECOVERY.md)进入。原SFT验收回执：[两步更新/保存](../../../exports/visual-steering-1202/public/sft-acceptance.json) · [813个tensor精确重载](../../../exports/visual-steering-1202/public/checkpoint-reload.json)。
