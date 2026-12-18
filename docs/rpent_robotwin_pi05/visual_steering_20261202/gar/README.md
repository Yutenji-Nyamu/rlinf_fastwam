# GAR · Generative Action Renderer for Agentic Robot Manipulation

**抽屉实验只检验一个问题。给同一条可执行路线，逐渐拿掉上游提供的目标后，动作专家能补回多少？**

开发时由 agent 写函数、看失败现场、修正逻辑。每次评测保持函数不变，输入来自现场观测。主干沿用多任务 π0.5、RoboTwin 抽屉与原先的 192 个场景，评测中没有在线 agent。GAR 尚未训练。

**当前固定函数**。[center](26_carry.md) 192 局全过，延后 200 个物理小步 179 局仍满足。参看[右手空拉、左手卡住](27_visual_feedback.md)和[同一个抓姿工具用于重抓的八组对照](28_retry.md)。开局使用视觉，后段仍用特权反馈。

此前进展。 [第一版双臂函数](19_stage_one.md)完成 151/192。现在[开局抓姿](24_visual_grasp.md)在同组 192 个初景均能抬稳。[完整任务](23_execution.md)同时看官方成绩和成功后再过 200 个物理小步的放置结果。[视觉与本体反馈](25_transfer.md)单独推进。

[研究与早期方案](EARLY.md) · [1176 带实图交互页](preview1176_photo.html) · [软提示组合与 188 局成功](../214_DRAWER_JOINT_36K.md)

[1176 交互示例](21_preview_1176.md) · [函数和特权替换清单](19_stage_one.md) · [左手视觉](20_object.md) · [实际抬起和释放](22_pick_place.md) · [分阶段训练](18_sft.md)

## 从这里读

|阶段|内容|进度|
|---|---|---|
|1 · 固定函数|[职责与空间](14_fixed_task.md) · [真实执行和引导稀疏化](17_dense.md) · [把手与物品视觉替代](15_vision.md)|整局已跑通首版，继续改进下降、抓持和视觉替换|
|2 · 构造数据并训练|[单阶段 SFT 设计](18_sft.md) · [50 条示教](05_data.md) · [开合时机](06_timing.md)|等函数输出稳定再定抽样分布|
|3 · 增量能力|[长窗口与一步蒸馏](16_horizon.md) · [增量顺序](18_sft.md#增量)|保留 50 步主干，单独比较|

## 读数方法

- [抽屉软提示正式评测](../209_DRAWER_QUEUE.md)来自已有模型。其成功数只用于定位现场和建立参照。
- 完整示教回放给执行器所有控制指令。它能回答数据是否可执行。现场函数只能读当前和过去，能否自主生成同样好的动作要独立评测。
- 模型输入有两张表，动作值和是否给值。示教计算规则见 [nested.py](nested.py)，位姿换关节见 [action_bridge.py](action_bridge.py)，放置和右手开柜见 [fixed_policy.py](fixed_policy.py) 与 [right_open.py](right_open.py)。
