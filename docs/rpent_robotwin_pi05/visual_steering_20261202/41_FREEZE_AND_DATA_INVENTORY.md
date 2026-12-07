# 12 月 7 日的造数断点

深圳 1 机于北京时间 11:01 暂停采集、失败恢复、服务器 Codex 标注和复核。两处调度入口保留现场，20 个在途场景已登记，原文件保留在 Data2。发布使用 CPU 读取这份快照。当前状态以[停机回执](../../../exports/visual-steering-1202/public/data-creation-hold-1207.json)和[逐任务账本](../../../exports/visual-steering-1202/public/data-freeze-by-task-1207.json)为准。

| 数据 | 截止断点 | 落点与用途 |
|---|---:|---|
| 官方专家 | 50 任务 × 50 条，549,787 帧 | 全量三相机、逐阶段语言、视觉目标、状态、动作已公开。[专家集](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Steering) |
| 首次推理自然成功 | 1,912 条 | 全部保留，786 条完成既有专家流程的阶段与点复核 |
| 首次策略失败 | 1,103 条 | 其中 100 条真实恢复成功，1,003 条截至断点仍失败 |
| 真实恢复成功 | 21 任务，100 条，66,616 帧 | 原动作前缀与实际纠正动作连续收录。[恢复集说明](43_RECOVERY_PACKAGE_AND_RESUME.md) |
| 设施跳过 | 185 次 | 记录原因，训练集只接收成功轨迹 |

首轮合计 3,200 场。恢复成功是 1,103 条策略失败的子集。仍失败的 1,003 条中，454 条处于待处理状态，549 条已结束本轮恢复预算。20 个在途场景中有 8 个已建本次恢复目录，其中 3 个已保存程序并实际执行过动作。逐一检查这些场景最后一条物理记录，均未出现漏记的原生成功。

## 保存在什么地方

| 位置 | 内容 |
|---|---|
| `/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-rollouts` | 原策略运行、介入点、恢复程序、逐动作三相机、状态、动作和原生终局 |
| 同一根目录下的 `collected-random-review-1206` | 新采样本的阶段划分、点复核与训练读取记录 |
| 同一根目录下的 `releases` | 专家包、恢复截止清单和本次公开数据 |
| `/data2/chenyiteng/visual-steering-20261203/archives` | A2B 探路数据、Sidney SFT 验收权重、旧时间奖励 GRPO 和 FP32 GRPO 检查点 |
| `/data/chenyiteng/deployment-20261202/visual-steering56` | 源码、队列配置、轻量证据、`DATA_CREATION_PAUSED.json` |
| 原 GitHub 大仓 | 代码、实验文档、逐任务计数、轻量检查结果及脚本 |

4 个已结束目录共迁入 Data2 **189.55 GiB**。原入口保留链接，经文件校验，旧 GRPO 的 CP2/154、FP32 的 CP46/47 与 SFT 验收权重均可访问。更多数据与 GUI 图片继续留在服务器或本地 E 盘。[迁移前后及逐目录记录](../../../exports/visual-steering-1202/public/completed-run-storage-1207.json)
