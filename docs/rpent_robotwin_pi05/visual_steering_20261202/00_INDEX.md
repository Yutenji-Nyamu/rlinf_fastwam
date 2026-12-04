# Agent＋VLA 视觉指令工程上下文

更新：2026-12-04。真实接线、小样本训练/重载和共享批量推理已验收；GRPO在完整CP47交卡，5/6卡先执行视觉主线。

**先读当前交付：[17 样例、标注、采集、训练与GRPO](17_CURRENT_DELIVERY_20261204.md)。** 工程细项在[04实现树](04_BASELINE_AND_ENGINEERING_TREE.md)，训练完整参数在09。

当前主干：RPent＋RoboTwin 2.0＋Sidney多任务π0.5，覆盖50任务；新细语言与视觉提示合成一份joint，做一次SFT，优先于GRPO。采集50×64运行，每卡8环境；A2B100保留为历史短测数据。本地HTML入口与最新队列见[20](20_LOCAL_GALLERY_AND_COLLECTION.md)。

2500局标签已齐，首批候选质量复查继续，新增9个例外已处理；实时数以17为准。抓取/操作圆点＋释放十字，不加线。样例直接在对话中切50任务×3条轨迹，每条多帧并排；常驻monitor、左右十字诊断、B32实测和恢复流程记录均保留。

本轮逐项核对见[14交付清单](14_REQUEST_AUDIT.md)。服务器最新快照见[13运行记录](13_OPERATION_AND_RECOVERY.md)，不沿历史CP数字判断当前进度。

## 按需查依据

| 要查什么 | 文档 |
|---|---|
| 标什么点、工具语义、补帧与纠错、不同执行样例 | [18 标注做法](18_ANNOTATION_METHOD_AND_TOOL_POINTS.md) |
| GRPO退步、终点奖励方案和实际组内信号 | [19 GRPO终点奖励](19_GRPO_TERMINAL_REWARD_REVIEW.md) |
| 上轮指令、全部批注、漏项和实际状态 | [14交付核对](14_REQUEST_AUDIT.md) |
| 唯一总览、当前依赖与下一步 | [04 实现树](04_BASELINE_AND_ENGINEERING_TREE.md) |
| 真实推理图像、工具调用与四帧训练样例 | [11 输入与输出](11_INPUT_OUTPUT_EXAMPLES.md) |
| 训练参数、细粒度语言、多任务SFT与评价 | [09 训练与多任务](09_TRAINING_AND_MULTITASK.md) |
| 阶段反馈、定位工具与恢复程序 | [10 工具与恢复](10_AGENT_TOOLS_AND_RECOVERY.md) |
| 全50任务、联合语言/视觉标注与流水线 | [12 全50数据](12_ROBOTWIN50_DATA_AND_LABELS.md) |
| GRPO崩溃原因、自动接回和真实吞吐 | [13 运行记录](13_OPERATION_AND_RECOVERY.md) |
| 每项做法的论文/源码依据 | [08 来源矩阵](08_RECIPE_SOURCE_MATRIX.md) |
| 用户原始想法与取舍来源 | [01 原材料提取](01_USER_IDEAS.md) |
| 既有推理、模型、动作与训练入口 | [02 已有工程](02_EXISTING_STACK.md) |
| 扩展相关工作与恢复路线 | [03 相关工作](03_LITERATURE_AND_CHOICES.md)、[06 恢复来源](06_RECOVERY_SOURCES.md)、[07 恢复沙箱](07_RECOVERY_SANDBOX_PLAN.md) |
| 准备期服务器快照 | [05 现场快照](05_SZ1_READ_ONLY_STATUS.md) |
| 研究边界、待核查细项 | [RESEARCH_CAVEATS](RESEARCH_CAVEATS.md) |

## 原材料与接续

原材料：[ICML 27.md](<E:/0school/研二上/icml 27/ICML 27.md>)、[11月29日ZIP](<E:/0school/研二上/icml 27/Learning to Follow Multimodal Instructions for Agentic Robot Manipulation (261129).zip>)。原稿中的TODO作为研究素材，执行范围以本轮聊天为准；历史交接见[原交接](../HANDOFF_VISUAL_STEERING_20261202.md)。

> 接续先读17，现场用ops/final_status_1204.py刷新。当前顺序：视觉自然采集/恢复→全50joint→一次B32/50k SFT及逐任务评价→GRPO从CP47续训→EXPO/RLT。保持H50/M10、QPOS14和原统计。监视是agent编写的常驻函数；真实失败与受控扰动分开；新joint同时包含细语言和视觉增量。

- [20 本地样例、两类点、采集与队列](20_LOCAL_GALLERY_AND_COLLECTION.md)
