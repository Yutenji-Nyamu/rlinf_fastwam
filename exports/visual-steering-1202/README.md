# Agent visual steering · 2026-12-07

造数已于 12 月 7 日 11:01 暂停。专家示教 2,500 条，首轮推理 3,200 场，真实失败已救回 100 条。独立恢复集保存全部 66,616 个动作和三相机原图。[文档索引](../../docs/rpent_robotwin_pi05/visual_steering_20261202/00_INDEX.md) · [断点与文件位置](../../docs/rpent_robotwin_pi05/visual_steering_20261202/41_FREEZE_AND_DATA_INVENTORY.md) · [公开恢复数据与读取方式](../../docs/rpent_robotwin_pi05/visual_steering_20261202/43_RECOVERY_PACKAGE_AND_RESUME.md)

研究目标是让多任务 π0.5 遵循 RPent 高层 agent 指定的物体、位置和子指令。专家示教、自然成功和成功恢复可按同一输入组织成一份视觉语言数据，做一次 SFT，再评估 50 个任务。正式训练尚未开始。

[打开本地样例网页](http://127.0.0.1:9045/?task=adjust_bottle)：50任务各3条、多帧并排、原图/标记图切换，全部图片在E盘。[本轮实现与取舍](../../docs/rpent_robotwin_pi05/visual_steering_20261202/20_LOCAL_GALLERY_AND_COLLECTION.md)。

本轮漏项和已交付清单见[14](../../docs/rpent_robotwin_pi05/visual_steering_20261202/14_REQUEST_AUDIT.md)。先看[真实输入输出与联合训练样例](../../docs/rpent_robotwin_pi05/visual_steering_20261202/11_INPUT_OUTPUT_EXAMPLES.md)，再看[50任务数据与标注](../../docs/rpent_robotwin_pi05/visual_steering_20261202/12_ROBOTWIN50_DATA_AND_LABELS.md)。[实现总览](../../docs/rpent_robotwin_pi05/visual_steering_20261202/04_BASELINE_AND_ENGINEERING_TREE.md)说明工程树与取舍。

## 当前已跑通什么

| 部分 | 真实结果与入口 |
|---|---|
| 原模型执行 | 尚未进行本项目 SFT 的多任务 π0.5，在 A2B-left / seed100000 的完整文字＋旧标记输入下，执行 **50＋50＋47＝147 动作，原生成功**，无 teacher 接管。[过程图](public/behavior-147-actions.png) |
| 标记遵循诊断 | 同初景、同一句“放到十字处”，只把十字从左移到右；两次均147动作放左，右十字未被遵循。首个实收RPC的文字/state/腕图相同，头图变化880像素。[实际输入和结果](public/marker-follow-pair.png) · [数值回执](public/marker-follow-1203.json) |
| Codex 常驻 monitor | Codex 原生 SDK 看图选点、注册监视代码，单次 `run_monitored_policy` 内连续执行 **146 动作／3 块**；开爪事件召回 agent，重新观察后原生成功并 finish。[实际记录](public/agent-monitor-transcript.json) |
| 新标记可见性 | 共享绘图器采用更大的彩色核心与黑边，服务器实际 OpenPI→PyTorch 预处理后仍清晰；旧／新只改变画法，点坐标相同。[真实224输入](public/marker-224-openpi.png) |
| 联合训练数据小样例 | `sample-joint-points-v1` 已构建 **A2B 153 帧／3 段＋stack2 311 帧／2 段**，共464帧；新 `Current instruction` 与同式抓放点已进入训练输入，原 state/action 精确保留。[图与数值](public/joint-points-samples.json) |
| 真实数据加载 | RLinf→已安装 OpenPI loader 读取 sample-joint-points-v1 通过：三相机各 `[1,3,224,224]`、state `[1,32]`、action `[1,50,32]`，原 mean/std，批次有限值。[loader回执](public/joint-points-loader.json) |
| 恢复采集 | 重放100动作→提前开爪10动作→本窗口Codex程序重新抓放，最终原生成功；1193个teacher样本已含纠正文字与实际TCP抓放点，转LeRobot并通过原OpenPI loader。[真实图](public/recovery-example-1203.png) · [数据与程序来源](public/recovery-example-1203.json) |
| 两卡 SFT 性能 | 12月3日晚同次B16/32/64短测为22.60/31.11/29.21窗口每秒；**B32/micro16最快**，每卡整卡峰值68.8GiB、GPU活跃率约91%。用户已选B32/50k，未启动。[完整实测](training/GLOBAL_BATCH_BENCHMARK.md) |
| 操作/目标点 | 现已统一圆=操作对象/抓持部位，十字=到达/作用目标，不要求松手；2500份标签已迁移。早期按铃、开盖、抓放3局417帧及5局881帧联合加载通过，当前语义见[18](../../docs/rpent_robotwin_pi05/visual_steering_20261202/18_ANNOTATION_METHOD_AND_TOOL_POINTS.md) |
| 自然成功采集 | click_bell/seed100000：Codex选操作点、注册monitor，VLA执行120动作后原生成功；实际120帧已留存并进入同一种标注转换 |

**完整50任务2500局prepare和语义标签已完成，首批213候选质量复查已结束；完整新增joint与正式SFT等待自然采集/恢复完成。** [最新回执](public/current-delivery-1204.json)。五条joint专家样例和一条受控恢复样例均通过原loader。

## 下一步与执行顺序

已完成全量专家标签；继续标注自然成功和成功恢复，再构建完整joint。目标根为 `/data2/chenyiteng/visual-steering-20261203/robotwin50/joint`，完成记录为 `BUILD_COMPLETE.json`。

推理支路先多次实际运行，观察常见失败，再写对应的常驻监视函数、从真实失败采成功恢复段。当前主动掉落样例用于检查采集/标注。

5/6 卡先完成 50 任务各 64 局自然采集及真实失败恢复，随后从原 Dojo 权重启动终点 1/0 的 FP32 GRPO，旧 CP47 保留。CPU 侧整理新增成功和恢复成功的轨迹，沿专家流程标注、交互看图并发布联合数据。新 GRPO、数据发布均完成后，从原 Sidney 权重做一次视觉语言 SFT（B32、每卡16、50k 更新）和 50 任务独立 seed 评价。自然采集每卡 16 环境，恢复最多 10 环境。[数据与执行顺序](../../docs/rpent_robotwin_pi05/visual_steering_20261202/33_EXPERT_RELEASE_AND_QUEUE.md)

12月3日晚batch短测在CP146后接卡、20:09交还；GRPO于20:28:39完整保存新CP147并继续下一轮。[交还与新检查点](public/grpo-return-batch-1203.json) · [更新后的完整曲线](public/grpo-1203/curves.html)。原owner识别native退出后，沿既有清理、最新完整检查点重启，异常分片日志另存；[实现与现场](../../docs/rpent_robotwin_pi05/visual_steering_20261202/13_OPERATION_AND_RECOVERY.md)。

## 共享接口与代码

```text
Codex 看原图，给当前指令＋原图像素中的抓放点／操作点
  → RPent 运行 VLA；常驻 monitor 触发后才返回 agent 重规划
  → 共享 renderer 改头图；双腕图和 state 保留
  → π0.5 输出 H50 原关节动作 → 环境执行并返回新观测

原专家示教＋自然成功＋成功恢复
  → 同一 renderer 画抓放／操作点＋新训练文字
  → 一份 joint → 一次 SFT
```

- [推理入口](inference/agent_tools.py)：agent 写一次monitor，局部持续执行原VLA；[共享绘图入口](inference/visual_guidance.py)当前使用`gr00t2-points-v1`，保留旧flat抓放点记录的兼容读取。
- 当前训练/在线/恢复共用`event_points`与同一绘图器，操作对象圆点＋当前到达/作用目标十字，十字不要求释放。同子任务保留点，下一子任务更新。旧[路径实现](inference/visual_path_guidance.py)仅保留历史源码，当前入口不启用路径、框或箭头。
- [数据流水线](data/robotwin50_pipeline.py)：恢复原记录、准备真实标注请求、接收逐局标注、合并 joint；[数据说明](data/README.md)保留原 A2B 入口。
- [训练入口](training/README.md)和[正式配置](training/config/sidney_visual.yaml)：原 RLinf SFT／OpenPI loader／flow-matching loss；[队列挂钩](ops/formal_before_expo.py)衔接既有顺序。`private/` 为现场临时证据，不发布。

模型合同继续是 Sidney revision `e49e2ab6c11f07511573b67261bd129e88d0a416`：**H50／M10、三相机、absolute QPOS14、原 mean/std、内部补到32维**。全参数FP32 master／BF16 compute；两卡global32，AdamW和50k更新日程沿原配方。

当前统一gr00t2-points-v1，不加线；点使用各自原头图像素坐标。新点标记在640×480上为圆半径12／十字半长20／线宽7／黑边5，320×240按比例取整为6／10／4／3；旧数据保留历史像素，新数据使用共享新绘图器。

## 来源与分支

| 来源 | 复用部分 |
|---|---|
| [GR00T 2 G.2](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf) | 当前子任务文字与抓放事件点；TCP投影、双臂schema和绘图尺寸为RoboTwin适配；p107路径暂缓 |
| [Action-Sketcher C.3](https://arxiv.org/html/2601.01618v1#A3.SS3) | 后续草图表达依据；本轮路径暂缓，不混入当前数据 |
| [RACER III-C.2](https://arxiv.org/html/2409.14674v1#S3.SS3.SSS2) | `Task goal`＋`Current instruction` 的联合文字组织 |
| [Sidney](https://huggingface.co/SidneyXie/pi05_robotwin)／[HINT](https://github.com/robot-hint/HINT) | 前者提供模型、动作、归一化与优化配方；后者提供 π0.5 视觉提示全参数 SFT 参考 |
| [Agentic-Teacher](https://arxiv.org/html/2611.17394v1)／[RACER III-B.2](https://arxiv.org/html/2409.14674v1#S3.SS2.SSS2) | 程序恢复主干／受控扰动后纠正并按成功筛选；本轮一条成功teacher续段已实际导出 |

源码归入既有 [SFT分支](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202)、[RPent旧链分支](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/rpent-visual-steering-20261202)、[RPent新版分支](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/rpent-latest-visual-steering-20261202)。旧链验收起点为 `3d2d6798855e7be1c7d88d49730a98653c26ab76`，新版起点为 `d712902bf7f037bb0855f5f36e23fbaecd37b458`；每批实际发布提交以[发布回执](public/published-rpent.json)为准。

## 12月2日历史验收

以下保留最初接线与 SFT 验收，当前数据范围和执行顺序以上文为准。

- **接线**：旧链33项／新版106项CPU检查；Codex看图选点后单次执行50动作并finish，`native_success=false`。实收头图／文字核对通过，双腕与state不变。[回执](public/agent-wiring-evidence.json)
- **旧双点数据**：A2B左右各50局，共100局／14,800帧；每局单臂一次抓放，左／右臂42／58局，raw/marked已完成。这版保留任务级文字。[统计](public/data-summary.json)
- **更新与存盘**：物理5/6两次真实更新，loss 0.0234／0.0259，四类参数均有非零变化；CP2 full_weights＋两分片合计82,869,289,080字节，namespace清理完成。[验收](public/sft-acceptance.json)
- **精确重载**：实际加载813个tensor，dtype／shape／值逐项一致。[回执](public/checkpoint-reload.json)
- **训练接续**：GRPO从CP87恢复并写出CP88；当晚首次启用队列，后续已改为当前的一次 joint SFT 路线。[续训](public/grpo-return.json) · [历史排队](public/formal-queue-armed.json)

细项来源见[08来源矩阵](../../docs/rpent_robotwin_pi05/visual_steering_20261202/08_RECIPE_SOURCE_MATRIX.md)，研究边界集中于[RESEARCH_CAVEATS](../../docs/rpent_robotwin_pi05/visual_steering_20261202/RESEARCH_CAVEATS.md)。
