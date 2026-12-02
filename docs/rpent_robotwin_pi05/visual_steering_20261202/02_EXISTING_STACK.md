# 已有主干与最小接线方案

核对日期：2026-12-02。本文件依据本地源码、既有运行回执；本轮只整理规划。现场路径与占卡情况以本目录服务器核查记录为准。

## 1. 推荐复用的主干

**RPent 负责看图、选目标、调用工具；Sidney 多任务 π0.5 负责把视觉指令变成动作；RoboTwin 2.0 提供场景、专家和成功判定；RLinf/OpenPI 负责监督训练。** “RT2”在这条工程链里指 RoboTwin 2.0。

| 部件 | 已有实物 | 本轮建议 |
|---|---|---|
| 高层推理 | Codex planner → RPent MCP 工具 | 先保留；让 agent 输出结构化目标坐标与短子任务 |
| 低层策略 | `SidneyXie/pi05_robotwin@e49e2ab6c11f07511573b67261bd129e88d0a416` | 从原多任务权重开始视觉指令 SFT |
| 执行 | RoboTwin QPOS14 动作出口、原生成功返回 | 保留 |
| 观测 | 头图、左腕图、右腕图；14 维关节/夹爪状态 | 只在头图叠加标记；腕图照旧 |
| 动作 | H50，14 维 absolute QPOS；10 步去噪 | 保留 |
| 训练入口 | `examples/sft/train_vla_sft.py` → `FSDPVlaSftWorker` → OpenPI SFT | 复用数据加载和 flow-matching 损失；新增标记数据 |

依据：[策略适配器](https://github.com/Yutenji-Nyamu/rpent_robotwin_lingbotvla/blob/3d2d6798855e7be1c7d88d49730a98653c26ab76/robots/robotwin/pi05.py#L50)。

已有成功回合是 `beat_block_hammer / demo_randomized / seed100000`：2026-10-15，π0.5 连续执行 50、50、15 步，115 步均来自该策略，环境 `eval_success=true`。

## 2. “画图”具体落在哪

当前调用实际是：

```text
agent → pi05_act(prompt=...) → 记录 prompt
观测 → policy_input() → 原 task_language + 三路原图 → π0.5
```

`patch_adapter.py` 明确写着 optional prompt 只记录；`pi05.py:65` 明确取 `observation["task_language"]`。本次工程主改动是让有效指导进入策略输入。

建议接口语义：

```text
agent 看当前原图
  → {frame_id, instruction, target: [u, v], marker_kind}
  → 本地固定函数按同一帧坐标画标记
  → 头部标记图 + 原腕图 + 原状态 + 有效短指令
  → π0.5 预测 H50 动作 → 执行一块 → agent 看下一帧
```

例如：“把瓶子放到右垫” → agent 给出右垫中心 → 本地画十字 → π0.5 执行。第一阶段固定一种图形、颜色和含义；“放置点”先始终表示目标落点。若采用抓点与放点两类，则各自固定颜色，并让训练标签具有同样语义。

绘图只需一次实现，agent 调用工具即可。`policy_input()` 是最直接的输入替换处；推理与离线标记共用同一绘图函数。原始图和标记图各保留一份用于展示；模型仍沿用三图输入。标点统一在原图像素坐标中生成，再与图像一起走原缩放/填充；涉及裁剪的数据增强同步变换标记。

依据：[工具定义](https://github.com/Yutenji-Nyamu/rpent_robotwin_lingbotvla/blob/3d2d6798855e7be1c7d88d49730a98653c26ab76/robots/robotwin/primitives.py)、[输入映射](https://github.com/Yutenji-Nyamu/rpent_robotwin_lingbotvla/blob/3d2d6798855e7be1c7d88d49730a98653c26ab76/robots/robotwin/pi05.py#L50)。

## 3. 权重、数据和归一化沿用什么

已有两份模型路径：

```text
/data/chenyiteng/models/lerobot/sidney-pi05-robotwin-e49e2ab
/data/chenyiteng/models/rlinf-native/sidney-pi05-robotwin-e49e2ab
```

采用第二份已转换模型配合 `pi05_sidney_robotwin`。既有转换回执记载 813/813 key 对齐、逐 tensor 相等，以及同输入/提示/噪声下与 LeRobot 动作对齐。旧 RPent 策略服务直接调用 `rlinf.models.embodiment.openpi.get_model`。

Sidney 数据契约为：

```yaml
config_name: pi05_sidney_robotwin
adapt_to_pi: false
extra_delta_transform: false
use_quantile_norm: false
num_images_in_input: 3
num_action_chunks: 50
action_dim: 14
num_steps: 10
```

动作和状态采用权重配套 mean/std，内部 padding 到 32 维；输出取前 14 维。左右臂各 `6 joint + 1 gripper`，不切换成末端姿态。

本地 LeRobot 训练数据重排字段已经定义：

```text
observation.images.cam_high        → images.cam_high
observation.images.cam_left_wrist  → images.cam_left_wrist
observation.images.cam_right_wrist → images.cam_right_wrist
observation.state                 → state
action                            → actions
prompt                            → prompt
```

标记数据沿用这些字段，以带标记头图作为 `cam_high`；源原图和 marker 元数据可单独保留。监督答案仍是该段专家演示的真实后续动作。放置到 A 和放置到 B 应分别配对应专家轨迹。

依据：[Sidney 配置](../../../rlinf/models/embodiment/openpi/dataconfig/__init__.py)、[数据键与变换](../../../rlinf/models/embodiment/openpi/dataconfig/robotwin_aloha_dataconfig.py)、[加载与归一化](../../../rlinf/models/embodiment/openpi/__init__.py)。

## 4. 训练更新哪些模块

主线采用原有动作监督：把专家 action chunk 加噪，π0.5 根据图像、短指令和状态预测去噪速度，优化 flow-matching MSE。无需在每个 minibatch 调用高层 agent。

| 配置 | 源码中实际效果 | 在本项目的用途 |
|---|---|---|
| `train_expert_only=False, is_lora=False` | RLinf 不调用 `freeze_vlm()`；按常规 SFT 联合适配感知/语言骨干和动作部分 | 推荐的标准训练主线，训练前以实际参数清单落定 |
| `train_expert_only=True` | 显式冻结整个 PaliGemma，含 SigLIP 视觉编码器和 Gemma；训练动作专家及相关投影 | 后续可对照“只让动作头适配”的情况 |
| `is_lora=True` 的既有 OpenPI 路径 | 在 PaliGemma 子树挂 LoRA；动作专家仍走原训练路径 | 双卡全量配方资源不足时的备选；两组统一采用同一参数范围 |

旧 RPent 推理配置里的 `train_expert_only=True` 服务于加载冻结模型；它不是本次视觉指令训练的配方。两种训练输入（语言、视觉标记）比较时，应采用同一初始化、可训练模块、数据轨迹和更新预算。

现有双卡模板提供：actor 0–1、microbatch 32、global batch 64、LR `2.5e-5`、20,000 steps、`train_expert_only=False`、FSDP `no_shard`。这些数值保存在模板中。规划先继承损失/优化器入口；microbatch 与训练步数按选定数据量和双卡实测确定，global batch 通过累积维持。资源评估从较小 microbatch 开始；需要分片时使用既有 FSDP。

依据：[SFT 模板](../../../examples/sft/config/robotwin_sft_openpi_pi05.yaml)、[SFT forward](../../../rlinf/models/embodiment/openpi/openpi_action_model.py)、[冻结定义](../../../rlinf/models/embodiment/openpi/openpi_action_model.py)、[现成 LoRA 分支](../../../rlinf/models/__init__.py)。

## 5. 最小工程树

以下是建议新增/接线项；尚未写入实现源码。

```text
已验收 RPent checkout
├── robots/robotwin/pi05.py          # 接收本次 effective instruction / 头图覆盖
├── robots/robotwin/primitives.py    # 提供结构化视觉指导工具
└── visual_guidance.py              # 固定标记绘图；推理和数据重用

RoboTwin 任务与专家
├── 一个具有两种有效目标的任务     # 每种目标有对应演示和成功判定
└── collect / relabel               # 专家末端/抓放事件投影为视觉指导

已验收 RLinf/OpenPI checkout
├── 一个 Sidney SFT 配置            # 原 checkpoint / stats / absolute QPOS
├── 现有 LeRobot 数据加载器         # 读标记图、指令与原专家动作
└── 原 SFT worker / flow loss       # 训练接收端

评估记录
├── 冻结权重 + 正确标记             # 先量当前接收能力
├── 语言 SFT / 标记 SFT             # 同轨迹、同预算
└── oracle 点 / agent 点            # 分开量接收端与完整系统
```

先把“换目标标记，动作是否换目标”做清楚，再扩展点到轨迹、解释、在线回流和 RL。具体待办与技术核查集中在 [RESEARCH_CAVEATS.md](RESEARCH_CAVEATS.md)。
