# 185 · 抽屉动作草稿盲审

[审阅流程与样本选择](interaction185.md) · [生成脚本](review185.py) · [原记录字段](rollout182.py)

**14 局，每局取开局和已执行 160 步时各一份草稿。** 实际 CPU 生成 28 份匿名输入、112 张图、56 份单轮对话，Fast-RUA 和 PEAR 各 28 份，共用相同画面与原计划。实测关节正解与当前实测手姿换算出的指垫中心最大偏差为 **0.0004 mm**。本步完成输入生成，模型审阅与动作重生另测。

## 生成和读取

用 NumPy、SciPy、Pillow。脚本旁放 [agent185.py](agent185.py)，[arm183.py](baselines183/arm183.py)、[tools183.py](baselines183/tools183.py)、[oracodec.py](baselines183/oracodec.py) 可同级或放在 `baselines183/`。从 183 同型双臂实测目录取 [kinematics.npz](baselines183/physical.py)，也可直接放在脚本旁。

```bash
GAR185_KIN=/path/to/kinematics.npz python -B review185.py MID OUT
```

`MID` 是 mid182 根目录，读取 `autonomous/100000/0/5/<seed>/`，也兼容解包后的 `autonomous/<seed>/`。每局需 `tape.npz`、`result.json` 和空的 `reaction.jsonl`。使用新的输出目录。只向 Agent 传单份对话，分别开新会话。

```python
import json
from pathlib import Path
from review185 import load_chat

root = Path("OUT/inputs")
key = json.loads((root / "index.json").read_bytes())[0]
fast = load_chat(root / key, "fast")
pear = load_chat(root / key, "pear")
```

每份消息含系统约定、四张 PIL RGB 图和文字。原始文件 `fast.json`、`pear.json` 以相对文件名指图。先看当前头图、左腕和右腕原图，第四张在同一头图上叠加拟执行轨迹。橙左青右，每 20 步一个点。横条表示夹爪开合轴方向，C 和 O 标出开度指令跨越 0.5 时的闭合和张开槽位。槽位 0 为当前状态，1 起为预测。两类消息共用原指令、步数预算、开合事件、每 20 步及关键槽位姿态。Fast-RUA 用世界系米和角度给绝对目标，PEAR 用机器人系厘米和弧度给相对原计划的修正。开度统一 0 关 1 开。

## 输入和评分分开

- `inputs/index.json` 仅列打乱的匿名编号。每份 `visible.npz` 保存原三图、当时 40 维本体状态、160×14 原始关节计划、当时三机标定和派生的双手指垫中心、旋转、指令开度及原头图像素坐标。指垫中心沿 TCP 局部 x 从 12 cm 移到 14.3 cm，再按[既有投影](example178.py)画到头图。数值坐标按原图 320×240，叠图放大两倍。
- `answers/index.json` 单独保存匿名号与种子、时刻的对应关系、配对、原局成败和[回看指标](agent185.py)，以及当前实测关节正解与实测手姿换算出的指垫中心最大偏差。原局成败可定位异常时段，逐段是否该改需另行判断。
- 第二段统一给原始 160 步提案，按 700 步上限显示剩余 540 步，不透露实际结束时间。若第一段改稿并执行，后续请接新观测。历史第二段只用于评阅原分支。
