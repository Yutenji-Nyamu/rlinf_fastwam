# 排序实验的评后交接与数据版本

## 已决定的执行顺序

1. 同一 Sidney 多任务权重出发，双卡总 B32。先把动作专家和 8、16、32 行三个排序提示分别训练到 20,000 步。
2. 四个最终存档齐后，每个做裸跑和 RPent，各用同一批 96 个新初景，合计 768 局。保存每步 loss、放大的尾段曲线、成功率、每个场景的执行及纠正证据。
3. 所有评测结束后登记完整组。先处理自然成功，生成原图和带标记视图。真实失败先用已有办法恢复，再处理复杂重排。只有真实救回并通过官方终局的有效纠正动作进入恢复池。每个仍有问题的例子保留原因及其处理回执。
4. 数据阶段结束，5、6 卡交还瓶子终点奖励 GRPO，从已保存的 CP10 续跑。尺寸排序在此等用户检查数据、各专家的完整与尾段 loss、同初景的裸跑与 RPent 成功率。用户从三个排序提示里选一份并决定是否进入后续阶段。槽 2–4 与指导训练均未排程。

在途的双卡训练沿用同一队列。已有进程通过独占锁将表和 GPU 交给后续作业。在未来正式交接时，程序核对四个最终存档、八组正式成绩和各组回收记录，写出 `feedback/decision-review.md` 和逐例 JSON。一次独立的临时数据测试覆盖了相同的代码路径，包括重复调用仅交接一次。[队列与报告代码](../../../exports/visual-steering-1202/ops/size_after_feedback.py) · [顺序测试](../../../exports/visual-steering-1202/ops/check_size_20k_order.py)

12 月 8 日，32 行提示已经完成 20k，最后三个连续 500 步窗口平均 loss 为 0.002977、0.003057、0.002941。双卡转入动作专家续训。排序提示的选择等待其余三项和八组正式评测。[四项运行及三池快照](../../../exports/visual-steering-1202/public/size-20k-review-status.json)

## 训练和评测怎样取样

官方固定版本的 `dataset/blocks_ranking_size/aloha-agilex_clean_50.zip` 提供 `seed.txt`。50 条的场景 seed 依序为 0、2 至 50；例如训练 episode 1 对应 seed 2。正式评测冻结 384000–384095，共 96 个，场景 seed 重合为零。两边都是同任务、clean 场景、Aloha-AgileX、三相机与相同动作定义。官方数据中的场景 seed 与作者优化器的训练随机种子 1000 各有独立含义。[原始数据版本](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/9dc9299c163db059931898a9f0852098a61155a1/dataset/blocks_ranking_size) · [逐条种子与指令频次](../../../exports/visual-steering-1202/public/size-clean-seeds-language.json)

训练由窗口继承所在轨迹的整任务句子，50 条共 33 种，频次不同。正式评测统一用 “Place large block, medium block, and small block at the center and sort them from largest to smallest.”，训练中有 4 条用这句。固定措辞使每对 A/B 拿到完全相同的指令。部分其他句子还指定手臂或动作顺序，检验措辞泛化可以另作配对评测。

## 已封存的分段与四槽约定

50 条完整示教共 23,170 帧，切成小、中、大块各 50 段。以松爪后连续两次确认该块在目标槽稳定为切换条件。100 个中途边界均查过实图，边界距松爪中位 6 帧。第 31 条示教最后一块被挡住，以官方成功终局收尾。H50 窗口截在本段末端。公网上的分段包包含原图版、标记版、三相机像素、状态、动作、细阶段与边界、读取器和逐文件哈希，离线即可读取。公开版本共 267 个文件，10,448,193,921 字节（10.45 GB）。[公开包核验回执](../../../exports/visual-steering-1202/public/size-subtasks-modelscope.json)[公开数据](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Blocks-Ranking-Size-Subtasks) · [本地每条四帧](http://127.0.0.1:9045/size-subtask-gallery.html)

| 槽 | 本次保留的用法 |
|---|---|
| 1 整任务 | 从冻结的多任务基座学习排序提示，全程启用。动作专家是另一条单任务对照。 |
| 2 当前块 | 槽 1 冻结，按小、中、大块各训一份。当前块放稳后换下一块。 |
| 3 子任务内标记 | 槽 1 和当前槽 2 冻结，同一物体的原图与带标记图拟按 1∶1。 |
| 4 恢复动作 | 已启用的旧槽冻结。按暂放让位、重抓或持物放稳等实际纠正动作分组，成功后返回子任务。 |

旧 96 局回放触发 153 次中途切换，仿真真值核对均已放对。66 条成功局中有 12 条漏过至少一个中途切换，主要出现在遮挡后。推理入口已有松爪后加密观察，下一阶段获选后再测闭环表现。[路由与分段细节](68_SIZE_SUBTASK_SWITCH.md)
