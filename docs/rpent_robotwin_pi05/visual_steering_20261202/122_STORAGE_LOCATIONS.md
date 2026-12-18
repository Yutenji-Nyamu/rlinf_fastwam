# 深圳 1 机大文件位置索引

[12 月 18 日三盘调整和入口](207_STORAGE_1218.md) · 下方保留之前的移动记录。

## 2026-12-17 · 三盘调整

**已核实净释放 /home 102.87 GiB、/data 96.92 GiB、/data2 304.74 GiB。** 7 个入口均可用，原目录与归档共核对 20,722 个条目。16:58 整盘可用依次为 276.8、297.0、559.3 GiB。净释放按本次操作统计，整盘可用也受同机其他写入影响。

容量用文件实际占用的块数计算。迁移目录的实体都在 `/data2/$USER/archives/cold-results-dec17/<原目录名>`，旧路径留符号链接。每个目录复制后先核对文件校验和、目录和文件清单，确认没有被使用，再切换入口并移除已核对的源副本。下表原路径均相对各盘的本人目录。

|原盘|原路径|对应实验|迁入 GiB|
|---|---|---|---:|
|/home|`results/rlt-next-short-20261114`|11 月 RLT 短实验|57.23|
|/home|`results/rlt-standby-storage-1126`|11 月 RLT 备用结果|45.64|
|/data|`models/size-ranking-1207/action-expert-raw/global_step_{47000,47500}`|尺寸排序，未入选评测的两份推理权重|30.87|
|/data|`projects/robodojo-openwam-sz1/checkpoints/Pi_05`|放瓶旧 JAX 权重|34.76|
|/data|`projects/robodojo-openwam-sz1/checkpoints/OpenWAM-Alpha-Sim-RoboDojo`|早期 OpenWAM 权重|23.13|
|/data|`results/pi05-noise-video`|早期噪声视频实验|8.16|

**只清理排序动作专家的续训分片。** 在 `/data2/$USER/results/size-ranking-1207/training/.pre-fast-action-expert-raw/` 的 `checkpoints` 和 `checkpoint-archives` 下，1、2、3、4、15、25、33、34、36、39、41、42、43、44k 共 14 个点改成仅推理，释放 504.53 GiB。各份 `full_weights.pt` 均保留，续训标志改为 `inference-only.json`，两份归档索引同步更新。5、10、20、30、35、40、45、46、50k 保留完整断点。正式评测、保护副本、当前抽屉训练和视觉缓存保持原位置。

## 2026-12-15 13:51 · 已完成

四组旧结果已转到 /data2 下本人 archives/cold-results-dec15/，目标名与原目录同名。原路径均为有效符号链接。按目录保留硬链接、校验文件内容和目录差异后切换，临时源目录已移除。全程仅处理本人指定实验。当前回中训练与仿真缓存仍在 /data 和主存。

|原位置|用途|原占用 GiB|
|---|---|---:|
|/data 下 results/fresh-rlt-20261119|11 月 RLT 对照|29.35|
|/data 下 results/rlinf-rlt|RLT 历史训练，含 click_bell|64.72|
|/home 下 results/bottle-stage-shards56|放瓶分阶段训练|74.12|
|/home 下 results/bottle-score56|历史放瓶评分|53.70|

- 排序动作专家清理 13、18、23、28、38k 五个中间版本及五个对应旧链接，约 257.37 GiB。45、46、50k 评测权重和保护目录保留。
- 旧全参数 SFT 500 和 1,500 步移除四个续训分片，约 123.48 GiB。各保留 full_weights.pt，逐份检查到 813 个张量。两份只用于推理。
- 核对了 click_bell 2,750 步源权重、恢复入口、特征模型及独立保护副本。迁移后原路径均有效。13:51 实测可用 /data 约 238 GiB、/home 310 GiB、/data2 1,310 GiB。下方 12 月 15 日较早记录仅为当时计划。

## 2026-12-15 · 实测目录与建议

- 新提示的训练窗口、四条接手前记录和教师轨迹在快盘部署目录下的 `size-ranking-1207/cabinet-priority/recenter-v1`。真正进入训练的恢复数据用 `recovery`。每局由 `seed-*/chosen.json` 指定成功目录，前段通过链接复用第一次验证的真实录像，不能按尝试次数删除目录。训练断点在快盘 `models/cabinet-clean-192/slot2-recenter-256-adamw`。相机试验在 `size-ranking-1207/sim-261214/accel61`。
- 快盘优先考虑结束的 `results/rlinf-rlt` 与 `results/fresh-rlt-20261119`，64.72 与 29.35 GiB。旧蒸馏和推理结果 `results/pi05-distill` 与 `results/pi05-policy-eval` 另有 33.04 与 22.17 GiB。
- 家目录历史放瓶分片训练和打分实验 `results/bottle-stage-shards56`、`results/bottle-score56` 分别 74.12、53.70 GiB。上述只建议校验后换盘并保留原入口。
- 机械盘 `results/size-ranking-1207/training/.pre-fast-action-expert-raw/checkpoints` 的 13、18、23、28、38k 为五个实际中间目录，每份 51.47 GiB。另 `training/raw/checkpoints` 下 500 和 1500 步两份早期全量 SFT，仅续训分片占约 123.5 GiB。建议优先保留最终、最低 loss、参与评估、保护清单和稀疏里程碑。以上尚未移动或删除。

## 抽屉任务增量

- 快盘 `/data/$USER`。原始示教在 `datasets/robotwin2/canonical/put-object-cabinet-aloha-clean50-20261023`。部署目录 `deployment-20261202/visual-steering56/size-ranking-1207/cabinet-priority` 存分段窗口、校准标记版 `aligned-v2`、试验回执、预热与调度状态。训练、断点与三组候选直接使用 `models/cabinet-clean-192`。部署前空余约 200 GiB。七项仅保存软提示、优化器与随机状态，按实际槽数规划约 10 GiB，三个候选直接引用完整断点。
- 主存 `/dev/shm/size-siglip-UID`。抽屉原图和标记图的不可变特征预计新增约 79 GiB，两份独立键。旧排序的 136 GiB 缓存保留至相应作业续训。
- 大盘 `/data2/$USER/results/cabinet-clean-192` 存候选种子筛选与汇总，`results/size-ranking-1207/evaluation96/*-cabinet-train-origin192-v1` 存正式 192 局原始记录。实验沿用原目录名。分段包目录 `put-object-cabinet-subtasks-v2` 在发布区，约 9.90 GB。`aligned` 和 `put-object-cabinet-subtasks-v1` 是把手校准前的中间产物，未用于训练。

更新至 2026-12-12 晚。表中路径相对各盘本人的目录，例如快盘的 `models/size-ranking-1207` 代表 `/data/$USER/models/size-ranking-1207`。容量以 GiB 计，父目录含子目录，按硬链接去重，不能把各行相加。体积仅用于判断量级。迁移或清理后，同步更新实体位置、可访问入口和最近一次变更。

## 先查本次排序训练

| 找什么 | 实际占盘 | 相对目录与作用 |
|---|---|---|
| 槽 3 标记图与工作目录 | /data，标记集 5.07 GiB | `deployment-20261202/visual-steering56/size-ranking-1207/slot3-training`，含 marked-clean50、三份作业、双卡对照和所选父权重索引。/data2 下同名训练入口为软链接。 |
| 槽 3 相机特征 | /dev/shm，另 67.88 GiB | 原图复用既有特征，标记版独立分配并按需填充，共享库按数据来源和模型配置分开。 |
| 冻结的三相机特征 | /home，67.88 | `models/size-ranking-1207/vision-bank-v1`，NVMe 持久副本。训练从共享内存读取 23,170 帧。重启可从此处恢复。 |
| 训练和评测配置、运行代码 | /data | `deployment-20261202/visual-steering56`。其下 `size-ranking-1207` 保存队列进度、固定种子表和试验回执。 |
| 小、中、大块槽 2 权重 | /data | 上述队列目录下的 `slot2-training/slot2-{small,middle,large}-256-adamw`。下方慢盘的 `training` 目录里有同名链接。 |
| 槽 1、动作专家、在用评测权重 | /data，约 152 | `models/size-ranking-1207`。其中 `working` 放动作专家、32 行和 256 行等工作目录，`eval192` 放入选权重。历史 8、16 行作业目录在慢盘。 |
| 评测、标记、恢复 | /data2 | `results/size-ranking-1207` 下的 `evaluation96` 包含现在的 192 局评测，协议按具体实验名识别。另有 `feedback`、`marked`、`marked-collected` 等。 |
| 历史动作专家 | /data2，约 1,513 | `results/size-ranking-1207/training/.pre-fast-action-expert-raw`。本轮清理后，独占的 checkpoints 1,091.2、checkpoint-archives 360.3、evaluation-weights 61.7。当前 `training/action-expert-raw` 链接到快盘。 |
| 早期全参数 SFT | /data2，约 309 | `results/size-ranking-1207/training/raw/checkpoints`，500 至 2,000 步四份，和只训练动作专家的曲线分开。 |
| 放柜、监视器与 SAM | /data2 | `results/cabinet-clean-192`、`results/size-monitor-dev-1207`、`models/size-sam`。 |

## 其他大目录

| 盘 | 相对目录 | 内容 |
|---|---|---|
| /home | `results`，约 662 | 其中 `home-first-1121` 约 144，含 FastWAM 开关和 Dojo 倒水。另有瓶子分阶段训练、评分和多组 RLT。 |
| /home | `deployment-20261118/geo-dense/handoff`，约 96 | 几何稠密奖励交接。 |
| /home | `projects/appendix-signals-20261111`，约 75 | 论文附录实验信号。 |
| /data | `datasets/robotwin2/canonical`，约 277 | RoboTwin 官方数据。 |
| /data | `models/protected-eval`，约 99，及 `archives/pinned-20261118`，约 90 | 已评估与明确保留的候选权重和历史实验，按保护清单保留。 |
| /data | `projects/robodojo-openwam-sz1`，约 145 | RoboDojo 工程与旧模型，含约 58 的 checkpoints。 |
| /data | `results/rlinf-rlt`、`results/pi05-distill`、`results/pi05-policy-eval` | 旧 RLT、少步蒸馏、单任务评测。 |
| /data2 | `visual-steering-20261203/robotwin50` | 50 任务的专家标注、采集、恢复和发布包，详见[数据索引](41_FREEZE_AND_DATA_INVENTORY.md)。 |
| /data2 | `visual-steering-20261203/archives`、`grpo-best` | 早期 A2B、Sidney 验收、GRPO 及各任务保留点。 |
| /data2 | `archives/experiments-1121`、`archives/experiments-1201`、`archives/cold-results-dec09` | 前两次旧实验迁移按来源盘查找，12 月 9 日迁入的是较早的 GAD、FQL 和旧训练。 |

## 最近一次变更

2026-12-12 晚只清理旧动作专家。移除 5,500 到 40,500 步之间每隔 1,000 步的 36 个半千步推理点，另移除 11k、14k、16k、19k、21k、24k、26k、29k、31k 的完整断点。共释放 1,018.95 GiB，历史曲线和日志保留。存档实体按原位置和文件清单核对，已同步注销指向旧点的链接和索引。45k、46k、50k 评测权重、最新、最低 loss 及每 5k 的代表点均已复核。相关六个检查点目录未发现失效链接。

建议迁移的 /home 约 103 GiB 和 /data 约 201 GiB 仍在原盘。若后续迁移，需据实际落点更新本表。[训练优化索引](107_TRAINING_SPEED_INDEX.md) · [分段和切换](113_SLOT2_PRIVILEGED_SORTING.md)
