# 代码、数据和发布位置

**公开完整版包含 50 个任务各 50 条专家轨迹。** 549,787 个训练时刻各有三相机原图、细指令、标记、14 维状态和动作。共 23.80 GB（22.17 GiB），其中 22.15 GiB 是相机压缩包。训练标记头图可用包内程序离线生成。[ModelScope 完整专家集](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Steering)

| 内容 | 数量及状态 | 入口 |
|---|---|---|
| 项目文档、推理和恢复、数据转换、训练配置、网页源码、轻量证据 | 大仓按实验分支发布；核对发布清单及七个 RLinf 原生文件，另核 RPent 两个原生分支 | [实验分支](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202) · [原 RPent 适配](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/rpent-visual-steering-20261202) · [新 RPent 适配](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/rpent-latest-visual-steering-20261202) |
| 专家标注 v0.1.1 | 已公开。50 任务各 50 条，549,787 帧，主包 18.09 MiB，另附一条完整三相机示例。其余图像由读取器按任务取固定版本 | [GitHub Release](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/robotwin50-expert-visual-v0.1.1) |
| 自包含专家版 | 已公开。通过未登录连接核对全部 55 个文件的路径和大小，并从公开下载端读出三相机、标点和动作 | [公开文件回执](../../../exports/visual-steering-1202/public/modelscope-expert-publication-1206.json) · [公开下载实测](../../../exports/visual-steering-1202/public/modelscope-expert-download-1206.json) |
| 新采自然成功、恢复成功 | 成功轨迹标细指令和点，通过逐帧对齐与审图再入联合包。展示批有 16 条自然成功、10 条恢复成功，共 10,448 步 | [积木恢复 16 帧](http://127.0.0.1:9045/blocks-ranking-size-100062-4x4.png) · [新采修订与网页](37_COLLECTED_CONTACT_REVIEW.md) |

从公开仓库实际下载标注和按铃任务的相机包，读出第 0 条轨迹第 40 帧。头图、双腕图、带标记头图都与服务器训练源逐像素相同，状态和动作也完全一致。新采数据完成阶段标注、训练读取和换样抽查，再进入联合版。[下载复核代码](../../../exports/visual-steering-1202/ops/verify_modelscope_expert_download.py)

下载完整专家版后，可直接指定包内的 `expert/cameras/<任务>.zip`。同一帧的头图、双腕图、细指令、标点、状态与动作全部来自本地文件。读取器把标记画在头图上。发布前从每项任务抽一帧，与服务器训练输入逐像素对读，50 项均一致。[逐帧读取器](../../../exports/visual-steering-1202/data/read_expert_release.py) · [发布校验](../../../exports/visual-steering-1202/ops/verify_expert_release.py)

### 比官方 clean 多多少

| 50 个任务合计 | 文件字节数 | 十进制 GB |
|---|---:|---:|
| 我们使用的 HF `aloha-agilex_clean_50.zip` | 23,780,715,316 | 23.781 |
| ModelScope 完整标注专家集 | 23,799,694,031 | 23.800 |
| HF 同目录另一套 `demo_clean.zip` | 23,375,659,439 | 23.376 |

和同源 ALOHA-AgileX 包相比，增量为 **18,978,715 字节（18.98 MB，0.080%）**。其中 18,968,189 字节是含逐帧标签、状态、动作和读取代码的压缩包，其余 10,526 字节是索引、说明、校验记录和许可。50 个 ALOHA-AgileX 原包在本版固定版本 `9dc9299` 与 12 月 6 日读取的 HF `main`（`3dc3b79`）上逐个 SHA-256 相同。若比较另一套 `demo_clean.zip`，差额为 424.03 MB。[HF 任务目录](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186/dataset/click_bell) · [逐项核算程序](../../../exports/visual-steering-1202/ops/compare_official_clean_sizes.py) · [字节数回执](../../../exports/visual-steering-1202/public/official-clean-size-comparison-1206.json)

魔搭公开材料称可托管不限大小的数据集。账号设置未给出个人剩余仓库容量。官方客户端对单文件 100 GiB、单仓 100,000 文件给出上传提醒。这一版共 55 文件，最大文件为三瓶入桶的相机包，1.53 GiB。[魔搭与 GRSS 的托管说明](https://www.modelscope.cn/posts/434742) · [官方客户端上传参数](https://github.com/modelscope/modelscope_hub#configuration)

最初的 RPent 对接记录和 12 月 2 日交接也在[项目目录](../README.md)。临时排障探针、账户运维记录、节点和私有运行日志仅存工作区或服务器。浏览器所需的实际帧保存在本地 E 盘，GitHub 保存展示代码和经选定的轻量样例证据。

## 每任务 50 条专家加 64 条正样本有多大

这是 2,500＋3,200＝5,700 条。3,200 是初始尝试总数，含失败与设施跳过。按 12 月 6 日 15:19 的 1,947 条新成功轨迹计算，距离每任务补齐 64 条成功样本还差 1,253 条。

按可公开训练包的实际编码估算：11 条自然成功共 2,704 帧，7 条成功恢复共 4,757 帧。按任务使用已采成功轨迹的平均长度估计新自然样本，成功恢复使用实际 34 条的平均长度。剩余缺口主要由自然成功补齐时，整包约 268 GiB；主要由较长的恢复轨迹补齐时约 324 GiB。规划磁盘或上传流量可先按 **270–325 GiB**。这里包含专家和新增正样本的三相机、指令、点、状态与动作。保留失败现场、仿真日志与原始回放占用的服务器空间另计。[发布格式](../../../exports/visual-steering-1202/ops/prepare_public_dataset.py)

10 月两批旧轨迹分别覆盖 41、46 个任务，每个动作块起点才有一组三相机图。可用于查询帧的动作监督和失败分析。当前逐动作联合版收录能够逐帧对齐的数据。要加入旧轨迹，需要按实际执行的动作重放补图，逐段核对原有边界帧。[旧数据实物盘点](34_NEW_TRAJECTORIES_AND_LEGACY_DATA.md)
## 12 月 7 日新增独立恢复集

100 条真实失败后恢复成功的轨迹已单独公开，21 个任务，66,616 帧，逐步三相机原图、指令、目标点、状态、动作和修复程序均可下载。GitHub 轻量包保存全部标注及数值轨迹。[ModelScope 全量数据](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Recoveries) · [GitHub 轻量包](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/robotwin50-recoveries-v0.1.0) · [字段、示例及来源差异](43_RECOVERY_PACKAGE_AND_RESUME.md)
