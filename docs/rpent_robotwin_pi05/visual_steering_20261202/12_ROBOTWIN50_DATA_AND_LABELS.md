# RoboTwin50：统一标记、细语言与数据进度

本轮更新：展示为[本地HTML](http://127.0.0.1:9045/?task=adjust_bottle)，50任务×3条、多帧并排；圆=操作对象/抓持部位，十字=到达/作用目标（不等于松手）。采集恢复每卡8环境，终点GRPO已排在视觉SFT和50任务评价之后。细节见[20](20_LOCAL_GALLERY_AND_COLLECTION.md)。

更新2026-12-04。目标仍是**同一个模型覆盖全部50任务的视觉语言指令遵循**。当前统一GR00T2式圆点/释放十字；非抓放任务用同一圆点表示操作/接触位置，先不加线；具体语义和执行臂写入当前子指令。全量任务和来源在[覆盖清单](ROBOTWIN50_COVERAGE.json)，标注与纠错详见[18](18_ANNOTATION_METHOD_AND_TOOL_POINTS.md)。

## 1. 当前做到哪一步

| 层次 | 实际完成情况 |
|---|---|
| 成功动作库存 | 50任务×50局＝2500局，549,787帧；复用原canonical，不重采这批成功动作 |
| 原生几何来源 | 固定版本50个官方ZIP全部恢复，23,780,715,316 bytes；提供TCP/夹爪/相机标定 |
| CPU prepare | **2500局全部完成**，原native与canonical state对齐最大误差0 |
| 语义标签 | 2500/2500全部完成；原101局起点已扩展到全50任务 |
| 后台任务 | 候选质量复查与特殊情况处理继续；完成与复查分别计数，见17现场 |
| 当前真实增强小样本 | A2B＋stack2各一局，合计464帧；纯抓放点＋新子指令，原loader通过 |
| 完整joint/正式训练 | 当前视觉优先于GRPO：采自然成功/失败并恢复，完成复查，合为一份joint，再SFT |

[本轮prepare完整统计](../../../exports/visual-steering-1202/public/preparation-summary-1203.json) · [50源包回执](../../../exports/visual-steering-1202/public/robotwin50-source-1203.json)。源齐、请求齐、标签齐、训练完成是分别记录的产物。

固定[RoboTwin任务版本](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/task_config/_eval_step_limit.yml)与[HF数据版本](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/9dc9299c163db059931898a9f0852098a61155a1/dataset)不变；adjust_bottle沿已有canonical别名pi0-aloha-clean50-v1，全量prepare已核state对齐。目标根为 `/data2/chenyiteng/visual-steering-20261203/robotwin50/joint`。

## 2. 格式统一：同一语言、同一图案、同一事件含义

```text
文字：Task goal: 原目标
      Current instruction: 当前具体动作＋对象＋目标关系＋动作臂
视觉：schema=gr00t2-points-v1
      event_points=[{arm,kind:grasp/contact/release,uv:[u,v]}, ...]
```

训练、推理、恢复共用[visual_guidance.py](../../../exports/visual-steering-1202/inference/visual_guidance.py)；坐标均为各自原始头图像素，左洋红、右青色，圆点/十字有黑边。仅头图增加标记，双腕、原state/action不改。当前入口拒绝旧path格式，旧path数据保留为历史版本。

抓前显示下一抓取与其后的释放；持物仍显示原抓点和下一释放；释放帧包含该对，之后切换/去掉。**语言分成接近、搬运两段时，同一抓放对不会被拆成“先只有抓点、后来才补放点”。** [select_point_events实现](../../../exports/visual-steering-1202/data/robotwin50_guidance.py)直接跨语言段查找真实事件，抓取/释放标签须由语义核实，不能把全部夹爪闭合都当抓物。

| 做法 | 原始依据 | 本项目具体接法 |
|---|---|---|
| 圆点/十字、臂颜色、当前子任务 | [GR00T2 G.2 pp102–104](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102) | 实录事件TCP经当前相机投影，抓放配对跨语言段保持 |
| 任务目标＋当前细指令 | [RACER III-C.2](https://arxiv.org/html/2409.14674v1#S3.SS3.SSS2) | 同一帧保存原目标和新的具体阶段句，进入task_index |
| 专家规则＋关键帧落实步骤/对象 | [VP-VLA §3.3](https://arxiv.org/html/2603.22003v3#S3.SS3) | 原专家程序给候选，多视图与真实状态决定逐局内容和边界 |
| 物理阶段和目标角色 | [HINT补充II–III](https://arxiv.org/html/2609.02653v3) | 作为接触任务精标依据；未标的physical_phase不冒充已完成 |
| 路径/草图/mask | G.2 p107、Action-Sketcher、HINT | 本轮暂缓，归历史/后续表达；不混入当前joint |

## 3. 全50任务怎样推进

按实际专家源码、同步三视图和夹爪事件逐局标注。用户已确认最小扩展：非抓放操作用`contact`圆点替代同臂抓点，方向/姿态写细语言；开盖、按铃已经产出实样。其余任务沿相同接口逐局落实。

| 类型 | 全部任务 | 标注重点 |
|---|---|---|
| 单次抓放 | move_can_pot；move_playingcard_away；move_stapler_pad；place_a2b_left；place_a2b_right；place_container_plate；place_empty_cup；place_fan；place_mouse_pad；place_object_scale；place_object_stand；place_phone_stand；move_pillbottle_pad；place_shoe | 明确对象、目的地、实际臂及一组抓放事件 |
| 多次抓放 | blocks_ranking_rgb；blocks_ranking_size；stack_blocks_three；stack_blocks_two；stack_bowls_three；stack_bowls_two | 每件物体/关系一个语义步骤；分段切换点对 |
| 双臂放置顺序 | place_bread_basket；place_cans_plasticbox；place_dual_shoes；place_burger_fries | 同步/先后顺序、各臂各物体各目的地 |
| 双臂共持 | grab_roller；lift_pot；pick_diverse_bottles；pick_dual_bottles | 两臂真实抓点；保持阶段可能没有释放，不补假释放 |
| 支撑＋操作 | place_bread_skillet；place_can_basket；place_object_basket；put_object_cabinet | 持锅/篮/门与操作臂的不同职责；接触段另核语义 |
| 交接 | handover_block；handover_mic；put_bottles_dustbin | 接收臂抓取与原臂释放重叠，逐臂对齐事件 |
| 重抓/倾倒 | hanging_mug；dump_bin_bigbin | 条件重抓/换臂；倾倒/挂接目标和姿态不能由点对完整代替 |
| 铰接接触 | open_laptop；open_microwave | 实际接触/开盖边界、施力点，转动方向写语言 |
| 直接接触 | click_alarmclock；click_bell；press_stapler；turn_switch | 对准、按压/拨动点；闭爪不算抓物，方向写语言 |
| 工具接触 | beat_block_hammer；stamp_seal；scan_object | 先拿工具，再确定功能接触/扫码目标与方向 |
| 保持与方向 | adjust_bottle；rotate_qrcode；shake_bottle；shake_bottle_horizontally | 实际抓持、姿态、转动/摇晃子指令；操作位置用圆点，方向/姿态由细语言表达 |

表中50个任务沿既有[源码库存](evidence/robotwin50_source_inventory.json)；不是只做A2B和stack2。正式评价用同一个更新模型遍历50任务，报告逐任务成功率与等权平均；训练前后同场景seed、同agent和动作预算，不增加语言单独训练组。

## 4. 真实语言标签怎样来

- original_instruction：原canonical整任务文字，保留在sidecar及Task goal。
- instruction/subtask_id：真实当前语义步骤，例如“用左臂把绿块放到红块上”，不是把整任务复制成所谓新语言。
- physical_phase：HINT式交互阶段的独立标注；未实际标注则为空。

stack2/3已从专家固定颜色顺序、每局记录的动作臂和匹配的事件数对齐出100局。A2B一局依据实际多帧/QPOS人工读图标注：0–58接近抓车、59–140搬运放置、141–152保持开爪，末段没有退回/抬升，所以不写不存在的动作。[具体标注JSON](../../../exports/visual-steering-1202/data/annotations/place_a2b_left/episode_000000.json)

其余2399局的请求含首末帧、均匀关键帧、夹爪事件邻帧的三视角图，附原文字、专家源码URL/SHA和帧号。**批量执行器已接通并启动四路CPU任务**：原关键帧每4行拆成独立图，避免整条长图缩到看不清；看不清时请求实际附加帧，每局最多3轮。事件必须与原记录匹配，操作点附可见参考帧，完成一局就保存并可续跑。任务源码全部固定SHA缓存，已消除在线取源码的依赖。

## 5. 可运行入口与已验收产物

源码：[robotwin50_pipeline.py](../../../exports/visual-steering-1202/data/robotwin50_pipeline.py)。服务器CPU执行，ROOT为上面的robotwin50目录。

```bash
# 已完成：全2500局原数据对齐、候选事件与真实多视图请求
python data/robotwin50_pipeline.py prepare --manifest "$ROOT/source_manifest.json" \
  --annotations "$ROOT/annotations" --requests "$ROOT/requests"

# 将真实语义响应增量合入同一个目录
python data/robotwin50_pipeline.py ingest --manifest "$ROOT/source_manifest.json" \
  --annotations "$ROOT/annotations" --responses "$ROOT/annotation-responses"

# 当前两个点式样例；不重复运行已存在的输出
python data/robotwin50_pipeline.py build --manifest "$ROOT/source_manifest.json" \
  --annotations "$ROOT/annotations" --tasks place_a2b_left stack_blocks_two \
  --limit-per-task 1 --output "$ROOT/sample-joint-points-v1"

# 全部真实标签齐后先构建专家部分；--resume跳过已构建的整局
python data/robotwin50_pipeline.py build --manifest "$ROOT/source_manifest.json" \
  --annotations "$ROOT/annotations" --output "$ROOT/expert-joint" --resume
```

完整50×50且全帧真实标签齐备才写BUILD_COMPLETE.json；样例只写SAMPLE_COMPLETE.json。正式队列只认完整joint。

新版两条样例实际生成于sample-joint-points-v1，state/action保持、状态对齐误差0；原OpenPI loader通过，三路224图、state32、H50×32，原mean/std。[数据回执](../../../exports/visual-steering-1202/public/joint-points-samples.json) · [loader](../../../exports/visual-steering-1202/public/joint-points-loader.json)

恢复示例的1193帧另有同式纠正语言＋抓放点，已转换/加载，当前用于检查采集与标签。后续先重复真实推理，从实际失败采成功纠正段，再并入同一个joint；原请求、失败前缀与介入位置保留作来源记录。[恢复流水线](10_AGENT_TOOLS_AND_RECOVERY.md)


## 6. 耗时工作怎样排队，成功轨迹怎样用

2500专家标签已齐；当前GPU按50任务各64次自然推理采集（请求seed100000起），在GRPO之前，沿原逐任务动作上限。原采集入口记录动作前RGB/state、实际QPOS14、相机标定、TCP/夹爪、agent细指令/点及工具结果。首批每任务2局是早期调通规模，已由现队列替换。

| 回合结果 | 后续用途 |
|---|---|
| 原专家成功 | 2500局主体，补语言和视觉后复用 |
| 自然策略成功 | 保留整局；同一种标签；可给恢复agent作成功参照 |
| 自然策略失败 | 看真实帧选介入点；重放记录动作；Codex写程序、执行、按真实反馈修改 |
| 原生判定成功的恢复 | 介入前缀＋成功恢复段合成动作示教，再补同一种语言/视觉标签 |
| 未恢复成功 | 留失败模式、程序及反馈，不生成成功动作标签 |

已先行跑完两局自然采集：按铃120动作、堆三块456动作，均原生成功；576帧已分别补细语言/点并通过原OpenPI loader。当前队列已扩为50×64，复用已完成回合；完成量以17现场为准，真实失败恢复仍待产出。[两条真实样例](11_INPUT_OUTPUT_EXAMPLES.md#7-新采的一条自然成功按蓝色铃顶)

每个入口最多3次恢复候选，是本次队列的起步预算。成功rollout、失败重放和修复数据合并来自[Agentic-Teacher §3与附录A–C](https://arxiv.org/html/2611.17394v1)；操作点的角色参考[MOKA](https://arxiv.org/abs/2403.03174)。

入口：[robotwin50_annotate.py](../../../exports/visual-steering-1202/data/robotwin50_annotate.py)；[natural_failure_pipeline.py](../../../exports/visual-steering-1202/inference/natural_failure_pipeline.py)；[原队列中的数据阶段](../../../exports/visual-steering-1202/ops/before_sft_data.py)。最终`joint`将专家部分与实际新增成功部分汇合，保留原Sidney归一化。
