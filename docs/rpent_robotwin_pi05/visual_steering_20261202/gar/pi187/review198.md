# GAR 旧评测与中间权重的恢复入口

2027-01-02。198 是盘点记录号，π187 仍按原计划训练和评测。本次只改变空间不足时可回收的文件和顺序。当前任务正常写入时不删原件。

两类归档都已核验，20:38 已接入实际看护。快照补档四个文件均完整回读，六份权重的远端整文件 SHA-256 和大小与本地一致，另从头、中、尾各读回 64 KiB。12 份权重说明和结构文件逐字节比对通过。首轮核验时未触发清理。

[归档清单和逐卷哈希](storage198.json) · [磁盘策略](capacity.md) · [快照恢复脚本](restore198.py) · [上次的十月评测](review197.md)

## 评测快照如何复原

在两个数据仓中核对 132 个候选 ZIP。旧包覆盖 75,135 个文件路径，另有 2,537 个路径共用 2,159 份内容。原件的磁盘占用为 22.31 GiB，新增的两卷、索引和说明合计约 562 MiB。按 SHA-256 复用内容，同时保留原实验、初景和决策时刻。训练数据、模型分数及原评测卷都不变。

|原目录与实验|原路径|旧卷覆盖|本次补的独立文件|复用依据|
|---|---:|---:|---:|---|
|[117 原始自主](../166_assets170.md)|4,154|4,154|0|30k、46k、50k，十步去噪的三个 [baseline 包](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar170-baselines)|
|[117 首代引导](../64_matrix.md)|21,540|21,540|0|44k、45k、50k 各五档。[原评测仓的 15 卷](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-pi05-Evaluations-261214/files?path=gar-v1%2Fput_object_cabinet-261221)及[最初的归档记录](../archive143.md)|
|[150 原专家对照](../108_steer150.md)|5,293|2,757|2,158|原专家 50k 一步生成。跨自主、反应式和四点引导，部分执行结果相同，复用 expert-50000-n1|
|[152 后续测试](../130_eval155.md)|11,694|11,693|1|[原速及快速](../125_milestone154.md) 3,180 份和[小心强度](../151_milestone163.md) 8,513 份。缺件是双路测速 53 号第 200 步输入。另见 [157 并发对照](../135_eval157.md)|
|[159 目录里的 GAR170](../177_results173.md)|34,991|34,991|0|90k、93k、100k 的 [19 组风格评测](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar173-dec25)。159 是程序目录版本|

旧包实际用到 43 卷。其中 23 卷校验本地 ZIP 与远端哈希并核包内成员，15 卷按原编码规则重建再比完整 ZIP 哈希，5 卷从远端完整读取并逐一查成员。对其余卷用中央目录的字节数、CRC 筛选，复用必须再匹配 SHA-256。新包只收仿真图像、状态、动作等数值数组，原始日志与运行环境不在清单。

[补档目录](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar-history-198)内的 [restore.zip](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar-history-198/restore.zip) 保存 77,672 个相对路径和 72,402 份独立内容的对应表。按需恢复时，每个旧包只下载一次。脚本校验 ZIP 和每个成员，要求目标为新目录，依赖 Python 和 requests。

```bash
python restore198.py recovered-150 --group 150expert
python restore198.py recovered-all
```

临时目录还原实测覆盖两卷新增内容的全部 2,537 个路径，另从已核完整哈希的 23 卷各还原一份，2,560 份都与原件逐字节一致。其余 20 卷通过前述整卷重建或下载校验。

## 六份权重和原里程碑的关系

原模型仓 311 个已有文件复查后均保持不变。六份权重各自的 SHA-256 在发布前无匹配，发布后在仓内各匹配一份。第二份预传与提交曾短时重叠，已终止多余进程，后续先传完再串行登记。每轮 30k 为中间留档，45k 为当时 90% 进度评测候选。三轮最后均为 50k。每个新增目录包含推理文件、说明和简化的结构信息，完整续训需要另外的训练状态。

|训练线|关系|历史记录|本次补档|
|---|---|---|---|
|143 一步 GAR|从单任务 50k 专家起步，108 条示范。原里程碑用 48k|[训练](../90_run143.md) · [六档成绩](../92_results145.md) · [146 里程碑](../93_milestone146.md)|[30k][143-30] · [45k][143-45]|
|149A 重抓|从同一 50k 专家独立起步，20,080 个训练起点。旧仓有 A 组结果，163 发布的 79k 属于另一条风格续训线|[数据](../105_data149.md) · [对照](../149_results162.md) · [163 里程碑](../151_milestone163.md)|[30k][149-30] · [45k][149-45]|
|152 风格|从一步 GAR 48k 起步，增加原速、快速、小心和高抬。原风格里程碑用 44k|[训练](../116_style152.md) · [154 里程碑](../125_milestone154.md)|[30k][152-30] · [45k][152-45]|

保留三轮各自的 48k、48k、44k 候选及全部 50k 末次存档。45k 虽有历史评测，旧评测包只提供动作等记录，单靠评测包无法重新运行该权重。新权重独立归档，原里程碑的选择不变。

## 保护当前任务的写盘

- 只在当前队列、任务和所需空间同时符合时处理。先用打包临时件和十月旧评测，再用已归档的历史快照和六份中间权重。每次处理前重查缺口、身份、内容与占用。先 30k 后 45k。训练使用的数据、缓存、权重和保护目录不在清单。
- 原 GRPO CP140 只涉及两份续训分片，合计 18.91 GiB。原迁移程序已退出，旧的 45 GiB 条件作废。两份只能合用，故在其他来源仍不足时作为一组处理。届时无法用这组分片精确续训该次旧 GRPO。完整推理权重和保护链接保留。
- 150k 存档前按完整存档 7.78 GiB、前次中测 3.74 GiB 及余量 1 GiB 估算。实际门槛随写入从 12.52 降至 11.23、8.64 GiB。150k 存档用时 14.88 秒，中测固定权重落盘后需留 2.16 GiB。真实切换未触发清理。
- 中测后，纯 Astra 按剩余局数、至多 16 路和已测每局体积估算。最后一批叠加下一段训练入口实际要求的 23 GiB。200k 末次存档额外计入 1,680 局终评输出，按前次自主、反应式、风格实测分开折算。以上 187 估计不直接沿用到下一次新训练。

[程序](relief198.py)沿用[原队列检查和互斥锁](relief197.py)。[隔离测试](test_relief198.py)覆盖部分写入、文件占用、内容改变、余量补足、两分片处置和保护权重不变。归档复核见[旧卷筛选](dedup198.py)、[117 复算](early198.py)、[老包核验](combine198.py)、[增量打包](data198.py)、[权重登记](weights198.py)、[发布回读和清单激活](read198.py)。

[143-30]: https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar143-one-30000
[143-45]: https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar143-one-45000
[149-30]: https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar149a-one-30000
[149-45]: https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar149a-one-45000
[152-30]: https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar152-style-30000
[152-45]: https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar152-style-45000
