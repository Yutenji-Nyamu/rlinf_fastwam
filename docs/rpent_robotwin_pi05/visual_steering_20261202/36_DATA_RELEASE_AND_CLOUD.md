# 代码、数据和发布位置

| 内容 | 数量及状态 | 入口 |
|---|---|---|
| 项目文档、推理和恢复、数据转换、训练配置、网页源码、轻量证据 | 大仓按实验分支发布；核对发布清单及七个 RLinf 原生文件，另核 RPent 两个原生分支 | [实验分支](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202) · [原 RPent 适配](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/rpent-visual-steering-20261202) · [新 RPent 适配](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/rpent-latest-visual-steering-20261202) |
| 专家标注 v0.1.1 | 已公开。50 任务各 50 条，549,787 帧，主包 18.09 MiB，另附一条完整三相机示例。其余图像由读取器按任务取固定版本 | [GitHub Release](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/robotwin50-expert-visual-v0.1.1) |
| 自包含专家版 | 已在服务器组包。三个相机的全部 50 个任务原始包、标注、读取器、清单及许可，共 55 个文件，23,799,694,031 字节（22.17 GiB）。50 个源包已校验散列，每任务一帧已做训练输入像素对读 | [来源与读取示例](33_EXPERT_RELEASE_AND_QUEUE.md) · [ModelScope 发布和匿名复核程序](../../../exports/visual-steering-1202/ops/modelscope_expert_release.py) |
| 新采自然成功、恢复成功 | 12 月 6 日 12:31 共 1,946 条正样本。已复核并走通训练读取的样例为自然 11 条、恢复 7 条。正式全量流程在恢复收尾后复用已审样本，处理其余轨迹 | [本地逐帧样例](http://127.0.0.1:9045/) · [随机抽取与修订](34_NEW_TRAJECTORIES_AND_LEGACY_DATA.md) |

ModelScope 专家版的发布顺序是本人账号授权写入、服务器上传、匿名按路径与字节数复核全部 55 份文件，成功以后写发布回执。表内的服务器组包状态记录于 12 月 6 日 12:31。新采数据完成阶段标注、训练读取和换样抽查，再进入联合版。

最初的 RPent 对接记录和 12 月 2 日交接也在[项目目录](../README.md)。临时排障探针、账户运维记录、节点和私有运行日志仅存工作区或服务器。浏览器所需的实际帧保存在本地 E 盘，GitHub 保存展示代码和经选定的轻量样例证据。

## 每任务 50 条专家加 64 条正样本有多大

这是 2,500＋3,200＝5,700 条。现有 3,200 指初始尝试，其中存在失败与设施跳过。按此刻 1,946 条新正样本计算，距离每任务补齐 64 条还差 1,254 条，缺口随新恢复减少。

按可公开训练包的实际编码估算：11 条自然成功共 2,704 帧，7 条成功恢复共 4,757 帧。按任务使用已采成功轨迹的平均长度估计新自然样本，成功恢复使用实际 34 条的平均长度。剩余缺口主要由自然成功补齐时，整包约 268 GiB；主要由较长的恢复轨迹补齐时约 324 GiB。规划磁盘或上传流量可先按 **270–325 GiB**。这里包含专家和新增正样本的三相机、指令、点、状态与动作。保留失败现场、仿真日志与原始回放占用的服务器空间另计。[发布格式](../../../exports/visual-steering-1202/ops/prepare_public_dataset.py)

10 月两批旧轨迹分别覆盖 41、46 个任务，每个动作块起点才有一组三相机图。可用于查询帧的动作监督和失败分析。当前逐动作联合版收录能够逐帧对齐的数据。要加入旧轨迹，需要按实际执行的动作重放补图，逐段核对原有边界帧。[旧数据实物盘点](34_NEW_TRAJECTORIES_AND_LEGACY_DATA.md)
