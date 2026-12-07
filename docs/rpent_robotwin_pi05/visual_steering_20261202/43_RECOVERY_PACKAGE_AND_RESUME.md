# 成功恢复数据集与续接位置

## 一条数据长什么样

原策略的确失败后，重放到选定的介入帧，用纠正程序接手。每个实际动作都记录头图、左右腕图、动作前 14 维状态、14 维执行命令、动作后状态和原生成功标志。目标点与当前指令按动作编号对齐。只在原生任务成功后将这条连续轨迹收进恢复集。[ModelScope 恢复集](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Recoveries)

例如，按尺寸排积木的种子 100062 共 1,454 帧。第 0–478 帧是原策略前缀，第 479 帧转入纠正段，第 767 帧重新抓取大积木，最后完成排列。[16 帧一页看完](http://127.0.0.1:9045/blocks-ranking-size-100062-4x4.png)

| 标签来源 | 数量 | 数据的含义 |
|---|---:|---|
| `expert_pipeline_reviewed` | 35 条 | 沿用专家数据的阶段划分、细指令、点复核与共享绘图器，保留原复核信息 |
| `execution_derived` | 65 条 | 前缀留有当时实际发出的指令和点，纠正段从程序指令、已执行工具的起止动作、真实物体与功能点重建。每帧记录来源，部分帧只有语言 |

两类都含完整三相机原图和实际动作。区分的是标注证据。65 条的工具步数只有与记录的整段动作总数相符才展开。手已经抓稳时，搬运目标仍可用十字表示。完成、退手或缺少可定位目标的帧可保留空点。前缀里当时下错的指令仍可通过原始字段追溯。[逐帧导出](../../../exports/visual-steering-1202/ops/release_recovery_labels.py)

共核对 66,616 行图像、状态、动作和标签的序号。每条抽起始、介入前一帧、第一步纠正和结尾，共 400 个时间点，包中原始记录与服务器采集文件逐字节一致。另从原训练表选 4 个样本，发布读取器重画的标记头图逐像素相同，状态和命令也相符。35 条复核样本占 17,340 帧，65 条按执行记录重建的样本占 49,276 帧。后者的 38,456 个纠正动作中，17,497 个可定位到具名工具步骤，其余保留当时的纠正指令。[完整核验统计](../../../exports/visual-steering-1202/public/recovery-release-verification-1207.json)

## 下载和读取

仓内 `index.json` 按任务、种子列出每条轨迹的长度、原前缀、纠正段、文件路径和 SHA-256。每条有独立的原始轨迹 ZIP 和标注文件。全包可离线读取，也可只下载一条。安装 NumPy 和 Pillow，在下载目录运行下面一行即可生成标记头图。[读取代码](../../../exports/visual-steering-1202/data/read_recovery_release.py)

全量 **15.84 GB（14.75 GiB）**，已核对 210 个公开文件，并以未登录访问下载两个不同标注来源的完整回合、读取器和绘图代码，校验 SHA-256，复现介入前后的实际记录。包内有逐动作对齐的 199,848 张原图、100 份修复程序及各自的介入场景几何。另附 99 条在动作结束后保存的三相机终局快照。双耳锅 100015 的记录器在保存额外快照前退出，实际最后动作、动作后状态及成功判定均已保留。[公开文件与下载回执](../../../exports/visual-steering-1202/public/modelscope-recovery-publication-1207.json)

只看标注和数值数据时，可取 GitHub 的轻量包，**8.56 MB**，含全部 100 条逐帧标签、动作前后状态和实际命令。[轻量 Release](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/robotwin50-recoveries-v0.1.0) · [发布与校验回执](../../../exports/visual-steering-1202/public/recovery-github-release-1207.json)

```sh
python read_recovery_release.py . blocks_ranking_size 100062 767 --output recovered-767.png
```

## 将来怎样续

1. 断点来自 `DATA_CREATION_PAUSED.json` 与 `results/data-freeze-by-task-1207.json`。前者记录暂停时间及两个调度进程的 PID 和启动标识，后者逐个保留在途回合最后一次尝试及已录制动作数。
2. 12 月 7 日 12:43 起，双卡用于独立的终点奖励 GRPO。造数仍在暂停。将来恢复时从已有采集、标注入口接续同一批场景。旧的采集转 GRPO 调度进程仍处于停止状态，它的接力任务已经完成。
3. 进程中断在修复动作中间时，保留未完成的物理记录，按原介入点重放。已生成的程序可原样复用，成功以新运行的实际终局为准。归档名含暂停时间。[断点复用代码](../../../exports/visual-steering-1202/inference/natural_failure_pipeline.py)
4. 从双瓶真值读取与阶段选择的一个失败种子开始，再决定是否继续 454 个待处理场景。自然成功未完成专家流程复核的还有 1,126 条，恢复成功尚待同级复核的有 65 条。正式视觉语言 SFT 待数据复核、联合版发布及本次 GRPO 完成后进行。

专家、自然成功、成功恢复三类产物及服务器存储的位置见[库存和停机回执](41_FREEZE_AND_DATA_INVENTORY.md)。
