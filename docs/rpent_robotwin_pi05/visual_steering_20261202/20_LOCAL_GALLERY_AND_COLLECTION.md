> 这是12月4日的历史说明；当前入口、数量、模型和并发统一见[00](00_INDEX.md)与[21](21_DELIVERY_20261205.md)。

# 本地样例、两类点、采集与队列

[打开本地网页](http://127.0.0.1:9045/?task=adjust_bottle)。文件在`E:/robotwin-review-20261204/site-v2`，约17MB；50任务各3条轨迹，每条4–9帧并排，按任务分页，原图/标记图切换，细指令直接显示。

## 这次展示事故怎样纠正

上次把“无需登录、方便看”错误归纳成了“优先聊天内嵌”；这次又把“独立网页”直接套到Sites，没有核对已有本地实验页做法。本轮只查询旧站，未发布新Sites版本。已纠正全局memory更新条、AGENTS、PROJECT_CONTEXT和HANDOFF：实验数据默认本地HTML＋本地HTTP地址；用户明确要求时才用其他形式。轻量源码自动同步原大仓的授权保持。

## 点的语义已统一

| 图形 | 含义 | 例子 |
|---|---|---|
| 实心圆 | 操作对象/抓持部位 | 锤柄、瓶子、门把手、锅把手 |
| 十字 | 到达/放置/作用目标 | 红块受击面、按钮、物体目标位置 |

十字不等于松手。抓放事件仍单独保留；方向、朝向、是否保持握持由细语言说明。2500份标签已统一，所有任务的点来源和特殊情况见[18](18_ANNOTATION_METHOD_AND_TOOL_POINTS.md#7-全50任务的两类点落点)。本轮专项检查未发现细指令仍写旧图形名称的冲突。

## 采集哪些数据，为何保留

| 数据 | 用途／当前处理 |
|---|---|
| 每动作头图＋左右腕图 | 组成逐帧SFT窗口；保留原320×240采集分辨率 |
| 动作前state14、实际action14、动作后状态 | 对齐监督并识别真实开合、执行终点 |
| 双臂TCP、头相机标定、当前指令/点、原生成功/步数 | 标注投影、恢复前缀和失败定位 |
| Agent输入输出、monitor、恢复代码与反馈 | 说明模型怎样决策和怎样纠错，便于样例复查 |
| 第四路前视相机 | 策略、标注、保存都不用；取消逐动作渲染/读取 |
| 深度、点云、分割、逐步视频、GUI | 原配置本就关闭；恢复确需深度时按调用获取 |

单局连接/进程错误重试一次后跳过，保留原因；真实任务失败不跳过，进入恢复。成功自然轨迹和成功恢复段都合入同一joint。每任务64次完成就尝试恢复该任务的失败。

锤击64次已完成并开始真实恢复。`seed100001`选中第133动作的持锤偏位状态；首次程序生成被旧180秒等待上限打断，尚未执行恢复动作。已将生成等待默认改为600秒，单次恢复总上限仍为1500秒，后续新启动的恢复自动采用；已在运行的尝试按原预算结束。生成超时保留为基础设施错误，不记作一次执行失败或成功恢复。[回执](../../../exports/visual-steering-1202/public/recovery-generator-timeout-1204.json)

## 实测渲染开销

同一静止场景，6次稳态平均，包含取图和像素读回：

| 渲染配置 | 秒/次 | 三路RGB变化 |
|---|---:|---|
| 原4相机、32 SPP | 0.835 | 原配置 |
| 仅头图＋双腕、32 SPP | 0.633 | 逐像素完全一致 |
| 仅三图、8 SPP | 0.372 | 各相机平均差0.96–1.12/255 |
| 仅三图、4 SPP | 0.290 | 差1.48–1.72/255；当前采用8 |

恢复每卡8环境、各一份常驻模型；实际约60GiB/卡、GPU满载，继续按完整成功/失败回合统计吞吐。当前仍保留H50、M10、原任务动作上限；不跳过物理动作。单环境SPP测量与16环境在线耗时分别记录。[原测量](../../../exports/visual-steering-1202/public/render-cost-1204.json) · [在线快照](../../../exports/visual-steering-1202/public/collection-parallel-v2-status-1204.json)

官方[配置说明](https://robotwin-platform.github.io/doc/usage/configurations.html)定义相机、数据类型与render_freq；[RoboTwin源码](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/envs/_base_task.py)默认32次光线采样；[SAPIEN说明](https://sapien.ucsd.edu/docs/2.2/tutorial/rendering/raytracing_renderer.html)解释采样数和渲染质量。这里按实际安装版本测量，只在RPent采集进程设置相机，不修改共享环境包。

## 唯一执行顺序

```text
50×64自然推理 → 每任务真实失败恢复 → 新成功数据标注
    → 与2500专家轨迹合成一个joint → 一次B32/50k视觉＋语言SFT
    → 原权重/SFT权重的50任务独立seed评价
    → 从原始Dojo权重开始FP32＋终点1/0 GRPO
```

GRPO保持256/G8/LR5e-6/每轮2更新、300轮和原固定32布局独评，去掉阶段分组与时间奖励。只准备与排队，当前5/6仍做视觉主线。[实际队列与CPU验收](19_GRPO_TERMINAL_REWARD_REVIEW.md#6-实际队列入口)

代码入口：`inference/collection_rendering.py`、`parallel_natural_collection.py`、`natural_failure_pipeline.py`；标签`data/point_semantics.py`、`robotwin50_pipeline.py`；网页`gallery/local-review.html`、`gallery/local-review.js`；后续队列`ops/after_visual_sft_1204.py`、`terminal_grpo_queue_1204.py`。实际改动、已完成与后续长任务分别记录，不把正在采集写成已完成训练。
