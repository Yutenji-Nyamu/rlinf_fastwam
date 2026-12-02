# A2B clean100：同轨迹语言／视觉 SFT 数据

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

当前 A2B 转换器明确处理一局中只有一只实际动作臂的示教，同一臂的事件按抓取时间排序。2026-12-02 22:59 取得的 full 日志含 ep0–98 共 99 局、14,649 帧；其中每局均为一对抓放，实际执行左臂 42 局、右臂 57 局。这是已读取日志的统计，最终数量由完成回执记录。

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
- 全量输出按上述 `full` 命令生成，完成状态以 `a2b-clean100/BUILD_COMPLETE.json` 为准。
