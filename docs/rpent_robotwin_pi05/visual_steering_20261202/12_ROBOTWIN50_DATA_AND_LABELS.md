# RoboTwin50：一份增强数据、一次视觉＋语言SFT

2026-12-03。目标是全50任务的视觉与细粒度语言遵循。A2B是已验收转换入口，stack2是多步样例；正式数据覆盖50×50局，全部进入同一个π0.5。参数继续见[09](09_TRAINING_AND_MULTITASK.md)。

## 1. 现有数据与真实恢复成本

- 固定RoboTwin版本`c3ddfa8b97d5519efa828b075999bd0006778e5e`的[`_eval_step_limit.yml`](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/task_config/_eval_step_limit.yml)列50任务；已逐个读取50个专家源码并记录方法/行号/SHA：[source inventory](evidence/robotwin50_source_inventory.json)。
- 深圳已有50个canonical根、每根50局，合计549,787帧。49根按任务名对应；`adjust_bottle`与`pi0-aloha-clean50-v1`已通过episode0全部139帧原HDF state[t]/action[t+1]精确匹配确认，全量build继续逐局核对。
- 官方固定[HF版本](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/9dc9299c163db059931898a9f0852098a61155a1/dataset)50个ZIP已全部恢复，共23,780,715,316 bytes（22.15GiB）；最后一包`stack_bowls_two`与固定版本SHA256一致。全量CPU prepare已自动接续，见[50/50源包回执](../../../exports/visual-steering-1202/public/robotwin50-source-1203.json)。[逐包清单](evidence/robotwin50_archive_inventory.json)保存大小及LFS SHA；已有成功动作无需重采。
- 源包：`/data2/chenyiteng/visual-steering-20261203/robotwin50/source/<revision>/...`；最终训练根：同上`robotwin50/joint`。动作/state/腕部图像保持canonical原值；头图加提示，文字写新的`task_index`，norm仍用Sidney原统计。

## 2. 为什么采用“路径＋可选事件”，而非全部双点

| 原始方法与定位 | 真实做法 | 本项目取用 |
|---|---|---|
| [GR00T2 G.2 pp103–104](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=103) | 从示教夹爪状态提抓/放事件，投影为抓取圆点与释放加号；当前子任务文字，没子任务则整任务 | 有明确抓放的片段使用事件点，保留真实动作臂；不伪造释放 |
| [G.2 p107仿真接口](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=107) | 时间着色EEF路径，并在下一抓/放事件加圆点 | 作为全任务通用几何主干：每段实际TCP路径，可无抓/放事件。两臂路径是RoboTwin适配 |
| [VP-VLA §3.3 Data Preparation](https://arxiv.org/html/2603.22003v3) | 规则分解任务；关键帧VLM判断当前步骤及对象/地点；后续分割得到逐帧mask/box | 专家源码提供候选语义计划，关键帧/视频落实当前步骤、对象、目标及帧段；本轮不新增grounding loss |
| [HINT Supp.II.1–2、III.1](https://arxiv.org/html/2609.02653v3) | 人工用多视角视频＋本体/力矩标free_move、pre_contact、transport_contact、dexterous_contact及目标角色 | 物理阶段另字段保存；夹爪事件不能替代所有接触边界。抓取关注物体、运输/持续接触关注目标 |
| [Action-Sketcher §3.1、App.C.1/C.3](https://arxiv.org/html/2601.01618v1) | 点/框/箭头/关系；自动事件切段后SAM＋GPT标注，主实验使用人工修订；同子任务参考草图配当前图和专家动作 | 按需要添加真实标注框/运动或旋转箭头；旋转语义不能只靠位置路径。保存参考/坐标来源，逐帧框需实际跟踪 |

共同schema只改变RGB提示与语言，不改变模型结构和动作损失。同一语义子任务使用其起止帧之间的固定TCP参考路径，切子任务时才换，匹配agent发一次提示、常驻monitor触发后再规划的时序；Action-Sketcher C.3同子任务共享草图为此提供依据。保留全TCP位置/四元数，画图默认16个等时采样点。16、颜色渐变、线宽属于可配置工程选择，论文未给这些确定数值。数据与推理都经过`visual_guidance.render_guidance`同一dispatch，再调用[visual_path_guidance.py](../../../exports/visual-steering-1202/inference/visual_path_guidance.py)；事件点继续复用原函数，可选box/arrow由实际标注提供。

在线agent输出同一个`schema: robotwin50-guidance-v1`：`paths:[{arm:"right",uv:[[u0,v0],[u1,v1],...]}]`，点按期望时间顺序排列，坐标是当前原始头图像素；双臂各一条path。可选`event_points`为真实语义抓/放点，可选`primitives`为目标框/方向箭头。它不需要示教world/TCP标签，这些只用于离线自动绘图；agent按G.2路径接口和Action-Sketcher的视觉草图表达当前子任务。

## 3. 全50覆盖分组

每个任务的源码行号、语义计划、原包及canonical路径均在[ROBOTWIN50_COVERAGE.json](ROBOTWIN50_COVERAGE.json)。已将下表逐项与该清单复核：50个唯一任务，无缺项、无重复。本表中的步骤来自实际专家代码，逐帧语言按第4节落实。

| 类型 | 全部任务 | 几何与语言落点 |
|---|---|---|
| 单次抓放 | move_can_pot；move_playingcard_away；move_stapler_pad；place_a2b_left；place_a2b_right；place_container_plate；place_empty_cup；place_fan；place_mouse_pad；place_object_scale；place_object_stand；place_phone_stand；move_pillbottle_pad；place_shoe | 当前任务原目标＋实际动作臂；核一组完整抓放事件，TCP路径＋抓放点 |
| 多次抓放 | blocks_ranking_rgb；blocks_ranking_size；stack_blocks_three；stack_blocks_two；stack_bowls_three；stack_bowls_two | 每件物体/堆叠关系一个语义步骤；事件按专家顺序对齐，按段路径/点 |
| 双臂放置顺序 | place_bread_basket；place_cans_plasticbox；place_dual_shoes；place_burger_fries | 双臂同时抓/分别放，或实际源码单臂分支；每段记录实际两臂与对应物体/目标 |
| 双臂共持 | grab_roller；lift_pot；pick_diverse_bottles；pick_dual_bottles | 双臂抓/抬/保持，允许无释放；并行两TCP路径，文字指明协作对象/姿态 |
| 一臂支撑＋另一臂操作 | place_bread_skillet；place_can_basket；place_object_basket；put_object_cabinet | 分清持锅/篮/门与放置臂；阶段按源码分支与视频落实，不把整段压成单抓放 |
| 交接 | handover_block；handover_mic；put_bottles_dustbin | 抓取→交接→接收→原臂释放→后续放置，双臂接触重叠必须保留 |
| 重抓/倾倒 | hanging_mug；dump_bin_bigbin | 源码含条件放下重抓/换臂；倾倒/挂接用路径＋方向/目标标注 |
| 铰接接触 | open_laptop；open_microwave | 接近接触→开盖/开门；无抓放事件仍有路径，接触边界由视频和源码确定 |
| 直接接触 | click_alarmclock；click_bell；press_stapler；turn_switch | 对准→按压/拨动；闭爪不等于抓取物体；路径配真实接触子指令 |
| 工具接触 | beat_block_hammer；stamp_seal；scan_object | 拿工具→对准功能点→敲击/盖章/扫码；扫码含双臂，目标/方向需实际标注 |
| 保持与方向 | adjust_bottle；rotate_qrcode；shake_bottle；shake_bottle_horizontally | 保留姿态与旋转/摇晃语义，无释放不补假点；必要方向箭头从视频/目标标注 |

## 4. 三种语言标签不能混称

1. `original_instruction`：原canonical整任务文字，如“堆三个方块”，逐帧原样保留sidecar。
2. `instruction/subtask_id`：当前语义步骤，如“用左臂把绿块放到红块上”；当前训练文本用`Task goal: ... / Current instruction: ...`，沿[RACER §III-C.2](https://arxiv.org/html/2409.14674v1)已有整任务＋当前指令组织方式。实际内容来自本任务专家顺序与视频。
3. `physical_phase`：HINT的接近/接触等物理交互分类，按可见证据另标；未作真实标注时为空，不用四个读图阶段名冒充训练标签。

自动标注当前实现覆盖stack_blocks_two/three（红→绿→蓝，事件数和顺序精确匹配，写实际动作臂）。其余进入关键帧请求，包括不符合预期事件数的样本。原来的`task-specified object/destination`泛化句已撤销，不能算新增细粒度语言。请求包含三视角关键帧、原文字、专家源码URL/SHA、全夹爪候选事件与帧号；Codex/VLM查看实际材料输出真实子任务与边界。一个任务的50局可能有不同动作臂/分支，每局单独落实。

已据实际四帧、QPOS和事件写好[A2B ep0真实标注](../../../exports/visual-steering-1202/data/annotations/place_a2b_left/episode_000000.json)：右臂靠近/抓粉色紫窗小车（0–58）→搬到金属屏幕手机左侧（59–140）→完成开爪、保留车在手机左侧（141–152）。140/152右臂六关节相同，末段不标退回或抬升。58保留为现有inclusive抓取采样端点；细分为实录事件与QPOS支持的本项目适配，未宣称HINT完整物理阶段标注。此JSON可直接ingest后与stack2构成真实联合样例。

## 5. 可运行流水线

新增源码位于[exports/data](../../../exports/visual-steering-1202/data/robotwin50_pipeline.py)，保留原A2B builder。运行只用服务器CPU：

```bash
python data/robotwin50_restore_sources.py --coverage ROBOTWIN50_COVERAGE.json \
  --manifest /data2/chenyiteng/visual-steering-20261203/robotwin50/source_manifest.json

# 两条样例：先合入已经看过真实图像/QPOS的A2B标签；stack2由实录事件对齐源码。
python data/robotwin50_pipeline.py ingest --manifest "$MANIFEST" \
  --annotations "$ROOT/annotations" \
  --responses data/annotations/place_a2b_left/episode_000000.json

python data/robotwin50_pipeline.py prepare --manifest "$MANIFEST" \
  --annotations "$ROOT/annotations" --requests "$ROOT/requests" \
  --tasks place_a2b_left stack_blocks_two --limit-per-task 1

python data/robotwin50_pipeline.py build --manifest "$MANIFEST" \
  --annotations "$ROOT/annotations" --tasks place_a2b_left stack_blocks_two \
  --limit-per-task 1 --output "$ROOT/sample-a2b-stack2"

# 全量prepare去掉tasks/limit；真实关键帧标注输出增量合并：
python data/robotwin50_pipeline.py ingest --manifest "$MANIFEST" \
  --annotations "$ROOT/annotations" --responses "$ROOT/annotation-responses"

# 全部标签齐后，在同一个dataset写新task_index和增强头图：
python data/robotwin50_pipeline.py build --manifest "$MANIFEST" \
  --annotations "$ROOT/annotations" --output "$ROOT/joint"
```

`ROOT=/data2/chenyiteng/visual-steering-20261203/robotwin50`，`MANIFEST=$ROOT/source_manifest.json`。源恢复每完成一任务就原子更新manifest，优先adjust_bottle/stack2，允许先做真实样例。prepare逐帧核原state[t]/action[t+1]，不靠prompt猜canonical映射；原动作和norm不重算。

ingest只是把真实输出写入统一annotation目录，不另建语言组。build要求所选每个episode全帧有真实指令，缺标签直接列清单。完整50×50且所有标签齐才写`joint/BUILD_COMPLETE.json`；小样例只写`SAMPLE_COMPLETE.json`。

**服务器已完成v3联合样例及真实OpenPI加载。** 数据根为`/data2/chenyiteng/visual-steering-20261203/robotwin50/sample-joint-v3`；同一子任务保持固定参考路径，切子任务时换路径和当前文字。共2局464帧，native/canonical最大状态误差均为0，动作与状态SHA见[逐样本回执](../../../exports/visual-steering-1202/public/joint-samples.json)。

| 实际episode0 | 帧数 | 已写入训练文本的当前指令 | 固定路径帧段 |
|---|---:|---|---|
| A2B左 | 153 | 右臂靠近并抓粉色紫窗小车；搬到金属屏幕手机左侧；完成并保持开爪 | 0–58、59–140、141–152 |
| stack2 | 311 | 左臂将红块放到堆叠起点；左臂将绿块放到红块上 | 0–141、142–310 |

[A2B图像＋文字预览](../../../exports/visual-steering-1202/public/joint-place_a2b_left.png) · [stack2图像＋文字预览](../../../exports/visual-steering-1202/public/joint-stack_blocks_two.png)。两图对应当前真实joint样本；A2B末段仅开爪，stack2分两次具体颜色/堆叠目标。完整整任务仍保留在`Task goal`，新增细指令进入`Current instruction`。

[joint-loader.json](../../../exports/visual-steering-1202/public/joint-loader.json)记录实际RLinf `official_sft_data_loader.py`→已安装OpenPI loader、LeRobot 0.3.3加载v3成功：三相机各`[1,3,224,224]`，state为`[1,32]`，动作目标为`[1,50,32]`，`finite_batch=true`。沿用Sidney mean/std（`use_quantile_norm=false`、asset `robotwin`），stats SHA256为`dce9aa230699df9ba9e6a8cc88c2bdb2b838e564000305df06b1845b811320cf`。共享renderer的16项CPU检查已通过。

全源恢复完成后，[依赖等待入口](../../../exports/visual-steering-1202/data/robotwin50_prepare_when_ready.py)已自动启动全量prepare，原调用为：

```bash
python data/robotwin50_prepare_when_ready.py --manifest "$MANIFEST" \
  --annotations "$ROOT/annotations" --requests "$ROOT/requests" \
  --log "$ROOT/full-prepare.log"
```

它只等待源manifest complete，随后调用同一prepare命令并退出；不生成泛化文字、不启动训练。完整关键帧请求属于后续真实语言标注的CPU产物。

## 6. 全50恢复完成后的实际接续

**当前现场快照：** [2026-12-03 13:24:52回执](../../../exports/visual-steering-1202/public/robotwin50-source-1203.json)确认50/50个源包齐备、`source_complete=true`。全量CPU prepare已处理125局，最近为`blocks_ranking_rgb/episode24`，该局state对齐误差为0，状态为`needs_visual_annotation`。真实语义标注仍未齐，`joint_ready=false`；第5节已通过的是2局464帧联合样例。

| 阶段 | 现有代码实际执行什么 | 产物与下一步 |
|---|---|---|
| 原包齐备 | 等待器看到50任务manifest `complete=true`后，调用一次`prepare`，不带`--tasks`或`--limit-per-task` | 遍历全部50×50局，不限于两个样例任务 |
| 全量CPU准备 | 每局读取canonical和原HDF，核state[t]/action[t+1]，取TCP及夹爪候选事件；已有真实标签复用，stack2/3事件数量/顺序吻合才自动写具体颜色、关系及实际动作臂 | `annotations/PREPARATION_REPORT.json`逐局列`labeled`或`needs_visual_annotation`；自动规则最多覆盖stack2/3的100局，实际数以报告为准 |
| 具体视觉标注请求 | 对其余每局生成首末帧、8个均匀帧与夹爪事件前后邻帧的三视角图；配原文字、专家源码URL/SHA、候选步骤、原帧号和事件 | `requests/<task>/episode_XXXXXX.json`及同名`.jpg`。无夹爪事件也生成均匀关键帧请求，不丢弃接触/旋转任务 |
| 真实细语言标注 | **当前没有自动调用Codex/VLM的批处理执行器。** 下一步由Codex按请求逐批读取实际图像和专家源码，必要时查看原Parquet更多帧，输出全帧连续区间、具体对象/关系/动作臂和来源 | 实际输出放`annotation-responses/`，使用上述`ingest`增量写回同一个`annotations/`；不把请求JSON或泛化句当训练标签 |
| 一份完整joint | 全部标注齐后，运行不带任务筛选的`build --output "$ROOT/joint"`；按每个真实子任务生成固定TCP路径、可选实际事件点，并写当前指令的`task_index` | 缺标签时列`MISSING_LABELS.json`，补齐后重跑build；仅50任务、每任务50局且全帧有真实标签时写`BUILD_COMPLETE.json`，再用已验收OpenPI入口读取完整joint |

目前已自动接续到**全部任务的CPU准备与具体标注请求生成**。接下来完成全量prepare及实际视觉标注与ingest，再构建完整joint并用原loader读取。固定path绘图和动作合同已由联合样例验证；继续补齐同一流水线里的全50语言/阶段覆盖，最终仍为一份增强数据、一次SFT。
