---
license: apache-2.0
library_name: lerobot
tags:
- robotics
- robotwin
- pi05
- soft-prompt
---

# RoboTwin π0.5 推理权重备份

本仓由 yutenjiNyamu 维护。两份权重共用同一个多任务基座。固定的 96 个尺寸排序 clean 场景中，各模型都接收三相机图像、机器人状态和整任务指令，均以裸模型评测。

| 权重 | 来源与用途 | 下载位置 | 体积 | 成功局数 |
|---|---|---|---:|---:|
| π0.5 多任务基座，50,000 步 | SidneyXie 训练并发布。本仓保留原始 LeRobot 权重、配置和归一化数据 | [根目录模型](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/resolve/master/model.safetensors) | 9.35 GB | 66/96 |
| 尺寸排序任务软提示，32 行，40,000 步 | 本项目在冻结基座上，用官方 50 条 clean 示教学得。启用槽 1 进行整任务排序 | [提示权重](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/resolve/master/prompts/blocks_ranking_size/rows32-step40000/size_prompt.pt) | 395,141 字节 | 71/96 |

**使用基座。** 下载仓库到 `original/`，按 Git 分支首页把原始权重转换为 RLinf 可读的 `native/`。分支包含环境、转换器和一组可直接推理的三相机输入。[基座初始化与推理命令](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/sidney-pi05-robotwin-inference-backup)

**使用 32 行提示。** 在同一个 `native/` 基座上加载 `prompts/blocks_ranking_size/rows32-step40000/size_prompt.pt`。推理使用两张 FP32 表，共 98,304 个参数。离线样例和仿真服务都支持加载这份提示。[一步推理与闭环服务命令](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/codex/sidney-pi05-robotwin-inference-backup/environment/RUN.md#32-row-size-ranking-prompt) · [同场景评测记录](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/110017505ca9a270279b10118d18a653d2888e0d/exports/visual-steering-1202/public/size-status-261210.json)

原始多任务模型归 SidneyXie 署名，固定版本为 `e49e2ab6c11f07511573b67261bd129e88d0a416`。根目录保留原版布局，作者卡和文件哈希在 `upstream/`。[原作者模型与版本](https://huggingface.co/SidneyXie/pi05_robotwin/tree/e49e2ab6c11f07511573b67261bd129e88d0a416) · [原作者模型卡](upstream/README.md) · [基座逐文件校验](upstream/files.json)
