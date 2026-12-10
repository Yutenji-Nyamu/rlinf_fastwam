# 多任务 π0.5 的来源与可运行备份

## 权重目录与推理

12 月 10 日起，原[公开魔搭仓库](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup)作为本项目的权重备份目录。根目录保留 SidneyXie 的多任务基座，原权重 9,354,050,752 字节。项目训练的尺寸排序软提示位于 `prompts/blocks_ranking_size/rows32-step40000/`，其中 `size_prompt.pt` 为 395,141 字节，含 98,304 个 FP32 参数。该目录备份推理所需的提示和说明。相同 96 个初景下，32 行提示为 71/96，原基座为 66/96；这是首批五组已评模型的最高分。[逐局结果](../../../exports/visual-steering-1202/public/size-status-261210.json)

两个模型共用同一推理分支。已从无登录公开下载核对提示字节，确认原权重哈希保持一致，并在 CPU 上为原始三相机观测加载任务提示，输出 50 × 14 个有限动作。[基座命令](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/c2157467d1421561b8ad03e1ff072ca847071b1a) · [提示推理与闭环命令](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/c2157467d1421561b8ad03e1ff072ca847071b1a/environment/RUN.md#32-row-size-ranking-prompt) · [推理实测](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/c2157467d1421561b8ad03e1ff072ca847071b1a/example/sorting-p32-replay.json)

## 初次基座备份记录

原作者 **SidneyXie** 在 LeRobot π0.5 base 上训练 RoboTwin 多任务策略，发布第 50,000 步权重。我们使用的是作者固定 revision `e49e2ab6c11f07511573b67261bd129e88d0a416`。ModelScope 上由 yutenjiNyamu 维护镜像，保留原始作者卡、训练配置、归一化、处理器及 Apache-2.0 许可。[作者的模型与源码版本](https://huggingface.co/SidneyXie/pi05_robotwin/tree/e49e2ab6c11f07511573b67261bd129e88d0a416) · [公开镜像](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup)

公开模型仓共 12 个文件、9,354,098,243 字节。已用无需登录的接口核到公开文件树和权重 SHA-256。[ModelScope 核验结果](../../../exports/visual-steering-1202/public/sidney-original-modelscope.json)

原始 safetensors 为 9,354,050,752 字节，SHA-256 为 `9a5381c3260fc58fdb4b90d17b93f9090bcbfbcd8e0287f9bf2acea2477a2bc3`。从作者快照重建时对 9 个上游文件逐个比对 Git 对象或 LFS 哈希。用于 GPU 评测的 RLinf 格式从该原始权重转换，去掉一个 tensor 名称前缀，保留 813 个张量的值和数据类型，再导出 OpenPI 可读的归一化数据。已直接逐字节比对原权重与实际推理权重中全部 813 个同名映射张量，对应形状、dtype 和 9,353,911,360 字节张量数据一致。公开包里的转换器可复现此步骤。[张量对照结果](../../../exports/visual-steering-1202/public/sidney-native-tensors.json)

既有大仓中另设独立推理分支。分支保存实际用到的 RLinf、RPent、RoboTwin、OpenPI 与 LeRobot 的源码、副本所对应的原作者或项目、模型转换、策略服务及环境分开运行的命令。依赖记录分成策略和模拟器两份，另附图像、腕图、14 维状态、50×14 的真实动作和固定场景输入。大型仿真资产按官方入口安装。[推理分支与运行说明](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/sidney-pi05-robotwin-inference-backup) · [原始 LeRobot](https://github.com/huggingface/lerobot) · [原始 OpenPI](https://github.com/Physical-Intelligence/openpi) · [原始 RLinf](https://github.com/RLinf/RLinf) · [原始 RPent](https://github.com/RLinf/RPent) · [原始 RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)

在备份代码上，用正式裸跑 seed 384000 的第一组观测运行一次 CPU 推理，实际产生 50×14 个有限动作。历史 GPU 成绩来自原部署的同一多任务权重，裸跑 72/96，RPent 66/96。还用备份里的模拟器 RLinf 0.4.0 和 rlinf-robotwin-runtime 0.1.1 加载 clean 配置、验证正式使用的资产目录及正常评测入口。推理和模拟器使用不同版本的 RLinf，运行说明分别指定了源码与 Python 路径。CPU 检查、模拟器入口及历史 GPU 评测均有独立记录。[分支提交与验证](../../../exports/visual-steering-1202/public/sidney-inference-git.json)

## 192 局并列 140 的两份排序权重

两份权重都使用原作者多任务基座、项目的同一批 50 条 clean 排序示教，在冻结的 192 个场景裸跑得到 140/192。256 行 AdamW 第 50,000 步保存两张提示表，共 786,432 个 FP32 参数，文件 3,147,653 字节。动作专家第 46,000 步保存完整 813 个推理张量，16,573,944,856 字节。魔搭传输包用 124 个无损分片，共 7,041,964,193 字节；在专家目录运行 `python restore_sorting_expert.py`，得到与评测时 SHA-256 完全相同的 `actor/model_state_dict/full_weights.pt`。项目新增权重与 SidneyXie 上游权重分别署名。

两者都可使用同一推理分支的 `tools/replay_input.py --native-model /path/to/native --policy-weights /path/to/file`。用还原的动作专家与 256 行提示各跑一次，均返回有限的 50×14 动作。每个权重目录包含逐种子成绩、固定评测协议标识和 SHA-256。[推理代码](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/4526d0c7705de2a1c20625deaf696913137b9966) · [两次推理回执](../../../exports/visual-steering-1202/public/size-sort-ties-replay.json)

两份权重已在既有公开目录上线。通过无登录文件树逐一核实 124 个分片的字节数和 SHA-256，并抽读远端权重字节。原始多任务权重及以前的 32 行提示仍可下载。[256 行提示](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/blocks_ranking_size/rows256-adamw-step50000) · [46k 动作专家](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts/blocks_ranking_size/action-expert-step46000) · [公开校验回执](../../../exports/visual-steering-1202/public/size-sort-modelscope-ties.json)
