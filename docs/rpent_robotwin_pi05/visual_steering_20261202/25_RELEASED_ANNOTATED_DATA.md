# 已发布的相关数据：检查到文件再推荐

核对日期：2026-12-05。只下载小型模型卡、目录和部分标注；完整多TB数据留在来源，不占本机磁盘。

| 来源 | 实际发布内容 | 当前最有用的地方 |
|---|---|---|
| [ViGAR RoboTwin2500](https://huggingface.co/DAGroup-PKU/ViGAR/tree/main/data/robotwin_segmented_2500) | 50任务×50clean，2500局、552287帧、3691阶段；实际annotations含action_text、起止帧和key_frame | **最接近现有2500局**，可交叉核对阶段文字与边界 |
| [TACOR RoboDojo](https://huggingface.co/datasets/Myungkyu/RoboDojo-taco-luna) | 8任务×100，25fps原动作、约1Hz子任务标注；实际瓶子入桶样例含对象像素位置 | 直接参考逐阶段语言和自动标注；有同属Luna的标注先例 |
| [RoboFailAtlas](https://huggingface.co/datasets/LianGroup-NJU/RoboFailAtlas) | 124354轨迹、85任务；RoboTwin50共81972，RoboDojo35共42382；29500条RoboTwin有结构化失败/进展/动作段标注 | **失败分类与monitor的最直接补充**；不是现成成功恢复示教 |
| [MM-ACT RoboTwin](https://huggingface.co/datasets/hhyhrhy/MM-ACT-data/tree/main/RoboTwin) | 已有clean/randomized压缩包；配套[RoboTwin Subtask_info](https://github.com/RoboTwin-Platform/RoboTwin/tree/Subtask_info)提供子任务信息 | 检查专家源码驱动的子任务分解 |
| [RoboTwin-IF](https://huggingface.co/datasets/RuFlect/RoboTwin-IF) | 275270专家回合、LeRobot v3，Pick/Placement指令遵循场景 | 指令/目标变化的评价设计；不是原50任务替代数据 |

ViGAR目录revision `a2cfab3df41f158ff135fd9544f369f29fdaadd3`；RoboFailAtlas `7e44523d7a2c6f1d8cba2aa7fdd0a67218594b3f`；MM-ACT `0d903db375b6bfb3603c6ce95bbf4d182411e864`；RoboTwin-IF `cf0f851d8ec2c05045c04a45f53b2a9d0f899e77`。小型检查脚本为`ops/fetch_related_dataset_metadata_1205.py`和`fetch_annotation_samples_1205.py`。

## 两条真实格式

ViGAR每回合包含`episode_index/task_name/frame_count/goal_mode/action_steps[{start_frame,end_frame,action_text,stage_index}]/key_frame`；区间为半开，其canonical状态49维。先核对seed、帧和动作表示再使用，不能直接覆盖当前14维数据。

TACOR实际`put_bottles_into_dustbin/ep000000.jsonl`中，decision_frame0选择左瓶并给0–1000尺度位置；25帧已进入放瓶指令。它提供细语言与部分对象位置，不等于全套抓点／目的地十字。

## 检查过但没有认作现成RoboTwin50标签的工作

- [Action-Sketcher](https://github.com/FlagOpen/Action-Sketcher)：当前可确认的[数据集](https://huggingface.co/datasets/petersonco/actionsketcher_libero)是LIBERO压缩包。
- [FineVLA](https://github.com/xlang-ai/FineVLA)：代码可看，但作者issue答复中大规模细标数据尚未公开。
- [HINT](https://github.com/robot-hint/HINT)：分割与训练流程有参考价值，未核到可直接下载的本任务50套完整标签。
- [VP-VLA](https://github.com/JIA-Lab-research/VP-VLA)：已有数据/脚本以RoboCasa、Simpler、OXE为主，不能写成现成RoboTwin50标签。

## 使用顺序

先用ViGAR辅助复核现有阶段，TACOR看细语言格式，RoboFailAtlas归纳真实失败与monitor触发，再按需要接MM-ACT源码信息。当前模型动作合同、两类点样式和自己的自然恢复数据保持统一；本轮没有把外部数据未经对齐混入SFT。
