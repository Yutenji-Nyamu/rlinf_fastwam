# RoboTwin50联合数据与A2B投影起点

2026-12-03：正式目标是全部50任务×50局，一份数据同时增加当前子指令和视觉提示。现有 `robotwin50_restore_sources.py → robotwin50_pipeline.py prepare/ingest/build` 复用原动作、补几何、生成关键帧标注请求并合并真实标注。两条sample-joint-points-v1实样共464帧，通过真实OpenPI loader；图、全文字与数字见[样例页](../../../docs/rpent_robotwin_pi05/visual_steering_20261202/11_INPUT_OUTPUT_EXAMPLES.md)，完整50任务入口见[12](../../../docs/rpent_robotwin_pi05/visual_steering_20261202/12_ROBOTWIN50_DATA_AND_LABELS.md)。

**全量prepare已完成：50任务2500局，对齐误差0；四路Codex正在补真实语义标签，50任务均已有实际标签。** 抓放464帧、操作点417帧、自然按铃120帧与堆三块456帧样例分别通过原loader；新增自然成功和后续成功恢复都按同一格式进入joint。[全量原数据统计](../public/preparation-summary-1203.json) · [当前图文](../../../docs/rpent_robotwin_pi05/visual_steering_20261202/11_INPUT_OUTPUT_EXAMPLES.md)。

以下A2B100记录保留为已验收的投影与短测起点；正式joint使用统一GR00T2圆点/十字、不加线，同时加入真实阶段文字；训练与在线共用gr00t2-points-v1。

输入是已有 canonical `place-a2b-left-aloha-clean50-20261023` 和 `place-a2b-right-aloha-clean50-20261023`：各 50 局，共 14,800 帧。原权重的动作契约不变：14 维绝对关节／夹爪，3 相机，50 Hz；H50 动作块继续由训练 loader 构造。

## 数据来源与对齐

- 原始数据：`TianxingChen/RoboTwin2.0`，固定 revision `9dc9299c163db059931898a9f0852098a61155a1`，`dataset/place_a2b_{left,right}/aloha-agilex_clean_50.zip`。
- 先复用 `/data/chenyiteng/datasets/robotwin2/source/<revision>/` 中原包；缺失则恢复到 `/data/chenyiteng/datasets/visual-steering-20261202/source/`。只读取压缩包成员，原 canonical 保持原状。
- 原 `policy/pi0/scripts/process_data.py` 使用 native `t` 的图像和 joint state，使用 native `t+1` 的 joint state 作为动作，最后一帧仅提供动作。因此每条 canonical 比 native 少一帧。生成时按这个关系核对 state 和 action。
- 相机来源是 `envs/camera/camera.py:get_config` 的 `intrinsic_cv/extrinsic_cv`：OpenCV 世界到相机外参。EEF 来源是 `Base_Task:get_obs → get_arm_pose → robot.get_*_ee_pose`。
- 标签先将记录的 EEF 转成夹爪中心 TCP：`p_tcp = p_eef + R(q_wxyz) × [0.12, 0, 0]`，单位米。2026-12-02 现场 `robot.py:get_*_ee_pose/get_*_tcp_pose/_trans_endpose` 明确给出两者差值，并与下方固定版本公开源码核对一致；只转换标签位置，动作／状态保持原值。
- 也已核对数据转换固定 tooling commit `c3ddfa8…` 的[官方 robot.py](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/envs/robot/robot.py#L505)：505–548 行采用相同 EEF/TCP 定义及局部 x 轴 0.12 m 差值。
- 图像经原转换器整图 resize 至 640×480；投影内参使用相同缩放。原动作、状态、文字和左右腕图保留。

## G2 标记

[GR00T 2 Appendix G.2](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102) 的事件语义用于 `relabel_g2.py`：未抓时取下一抓及其后释放；持物时沿用该抓点及下一释放点。每帧将事件 TCP 世界位置投影到当前头图。

RoboTwin 归一化夹爪 0 为闭、1 为开；这里用明确的 0.5 中点检测闭／开转换，写入 source manifest。这是本数据转换的参数。A2B 任务按示教实际使用的臂着色，任务名中的 left/right 表示放置关系，不表示执行手臂。

绘制只调用 [共享渲染器](../inference/visual_guidance.py)：抓取实心圆、释放十字、左臂洋红／右臂青色。像素尺寸由共享常量决定，训练与推理共用。

12月3日选定的新样式以640×480的圆半径12、十字半长20、彩线宽7、黑边5为参照，按分辨率缩放。12月2日的`a2b-clean100`仍保留旧小标记；新样式数据使用新输出目录。

### 每帧的明确约定

对一对示教事件 `g=grasp_frame, r=release_frame`，采用以下时间规则：

| 当前观测帧 | 主图上的点 |
|---|---|
| 抓取前 `t < g` | 下一抓取 `g` 的 TCP 点＋其后释放 `r` 的 TCP 点 |
| 抓取与持物 `g ≤ t < r` | 保留同一对 `g/r` |
| 释放端点 `t = r` | 保留同一对 `g/r`，本帧计入被标注的释放动作 |
| `t > r` | 同臂有下一对则切到下一对；没有则本帧不画标记 |

`release_frame` 在数据中是夹爪首次越过 0.5 开侧的样本。G.2 未规定离散事件帧归属；本项目选择包含该释放端点，代码保持 `t <= r`。每个事件的世界点固定，用**当前观测帧 t** 的相机内外参投影，并绘制到该帧头图；动作仍为原转换器对应的 `t+1` 关节目标。

### 本轮数据接口

```text
同一示教的文字 + state/action + 三相机
  ├─ raw：原头图
  └─ marked：按实际动作臂，在当前头图画 grasp_uv/release_uv
```

线上对应 `(instruction, arm, grasp_uv, release_uv)` 输入，复用同一绘制函数后交给原 QPOS14/H50 策略。离线点来自专家事件，线上点来自 agent；两者共享坐标与绘制接口。

当前 A2B 转换器明确处理一局中只有一只实际动作臂的示教，同一臂的事件按抓取时间排序。全量已完成 ep0–99 共 **100 局、14,800 帧**；每局均为一对抓放，实际执行左臂 42 局、右臂 58 局。[全量完成统计](../public/data-summary.json)

## 输出

```text
/data/chenyiteng/datasets/visual-steering-20261202/
  source_manifest.json
  source/<revision>/...              原包，按需恢复
  a2b-smoke2/                        初次 EEF 预览，仅保留排查记录
  a2b-smoke2-tcp/                    修正后的各任务第 0 局，共 2 局
  a2b-clean100/
    raw/                            原图 LeRobot v2.1
    marked/                         仅头图变化的 LeRobot v2.1
    labels/episode_*.jsonl           每帧事件、原始帧号与像素点
    episodes_manifest.jsonl         源轨迹、事件与动作/state/text哈希
    preview-place_a2b_{left,right}.jpg
    BUILD_COMPLETE.json
```

两个版本的轨迹顺序、逐帧 prompt、state、action、腕图和索引完全共用。canonical 每局文字通过原 `task_index` 读取，合并时只重编号。marked 的主图重新写为 PNG，并重新计算该图像的 episode statistics；状态和动作统计沿用源数据。

A2B短测使用 `marked`：视觉标记加完整文字。`raw` 保留为同轨迹的原图参照。这份历史A2B数据的文字仍是原任务级指令；全50正式joint增量加入真实子任务语言，展开样例见 [真实输入与输出](../../../docs/rpent_robotwin_pi05/visual_steering_20261202/11_INPUT_OUTPUT_EXAMPLES.md)。

## 服务器执行

源码部署根：`/data/chenyiteng/deployment-20261202/visual-steering56`，保留 `data/` 和 `inference/` 相对关系。

```bash
bash /data/chenyiteng/deployment-20261202/visual-steering56/data/run_prepare.sh smoke
```

该命令只用 CPU，恢复两份原包并生成各一条真实示教的标记和预览。预览与训练 loader 验证后生成全部数据：

```bash
bash /data/chenyiteng/deployment-20261202/visual-steering56/data/run_prepare.sh full
```

`build_visual_pair.py` 直接写 LeRobot v2.1 Parquet，沿用已有 `toolkits/lerobot/merge_lerobot_datasets.py` 的合并结构；不依赖新的 LeRobot 版本，不上传数据，不创建 GPU 上下文。

## 已完成验证（2026-12-02）

- TCP 两局样本完成，共 306 帧。left 任务实际用右臂，抓／放帧 58／140；right 任务也用右臂，55／140。原生 joint 与 canonical state／下一帧 action 的对齐检查通过。
- 两张真实预览确认抓圆位于玩具车／蓝色订书机，抓取帧位于夹指间；释放帧十字对应示教 TCP。初次 EEF 预览的腕部偏移已由源码给出的 TCP 变换修正。
- 实际旧版 OpenPI＋LeRobot 0.3.3 loader 已读取 TCP marked 样本：三相机各 `[1,3,224,224]`，状态 `[1,32]`，动作块 `[1,50,32]`，batch 有限，使用 Sidney 原始 mean/std。回执在 `../private/data-loader-tcp.out`。
- 全量输出已生成 100 局、14,800 帧，原生 state 与 canonical 对齐最大误差为 0；完成标志为 `a2b-clean100/BUILD_COMPLETE.json`，汇总见 [全量完成统计](../public/data-summary.json)。

## 一条成功恢复轨迹的标注样本

`export_recovery_example.py` 读取旧链逐动作记录的 `prefix_replay/` 与 `teacher/`，按真实执行顺序拼成一条成功轨迹。它沿用上述单动作臂、抓放事件、inclusive释放端点与共享绘图函数；直接用记录中的TCP及每帧K/外参投影，保留原三图尺寸、文字、state和实际执行的action14。

```bash
python data/export_recovery_example.py \
  --records-root "$RUN/native_steps" \
  --output-dir /data/chenyiteng/datasets/visual-steering-20261202/recovery-example-01
```

输出为逐帧 `samples.jsonl`、三相机PNG及原头图、`episode.json`汇总。最后一个动作的after-state参与事件检测，因此末动作打开夹爪也能标出释放事件；它不增加一条虚构图像或动作。在线agent点只保留在原采集记录中，导出标签完全由这条成功轨迹的TCP事件生成。

受控扰动后的恢复样本使用 `--teacher-only`：只导出从真实介入状态开始的成功teacher段，保留原生动作计数；扰动动作单独留在采集记录中。该段沿用实际闭／开事件，不补造此前抓取标签。

### 将成功teacher样本交给同一OpenPI loader

`recovery_to_lerobot.py`把上述成功`--teacher-only`导出转为单局LeRobot v2.1，读取既有canonical Parquet schema/features，使用记录中的`training_text`、state/action14及三张真实图。它不改动作对齐、不缩放图像；320×240图像如实写`[3,240,320]`元数据，fps继承canonical。必要的canonical float32存储转换记录`max_abs_error`，原始`samples.jsonl`完整保留。

```bash
python data/recovery_to_lerobot.py \
  --source-export "$RECOVERY_EXPORT" \
  --canonical-template /data/chenyiteng/datasets/robotwin2/canonical/place-a2b-left-aloha-clean50-20261023 \
  --output "$RECOVERY_EXPORT-lerobot"
```

**2026-12-03实际通过：** 受控掉落后的teacher恢复成功，导出并转换了1局、1,193帧teacher监督；原生前缀100步和扰动10步单独保留。三张图均为真实320×240，元数据写`[3,240,320]`，fps为50；state/action转canonical float32的最大误差均为`2.384185793236071e-8`，原`samples.jsonl`保留。数据根为`/data2/chenyiteng/visual-steering-20261203/recovery-1203-02/lerobot`，见[恢复与转换回执](../public/recovery-example-1203.json)。

同一真实OpenPI loader已读取该单局：三图各`[1,3,224,224]`、state `[1,32]`、动作`[1,50,32]`，`finite_batch=true`，沿用Sidney原mean/std；见[loader回执](../public/recovery-loader.json)。本次仅生成`SAMPLE_COMPLETE.json`，正式训练配置与50任务完成标记未改变。
