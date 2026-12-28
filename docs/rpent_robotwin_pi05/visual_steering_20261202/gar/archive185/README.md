# GAR 182 五任务终评与两份里程碑

[完整五题和风格复算](winner.md) · 180,000 步原速 867/960，177,500 步原速 859/960 并保留四档风格。200,000 步原速 863/960，保留续训分片。

[五题训练数据](../hub182_pool.json) · [10 万步中测](../hub182_assets.md) · [训练与评测入口](../inventory182.md) · [三份权重的引导响应](../decision185.md) · [研究计划](../plan185.md)

## 里程碑如何选

182 采用五任务联合训练、窗口 160、单步生成，20 万次更新。用户指定先保护最低训练损失的 177,500 步权重。三份候选均评测同一批 5 × 192 个初景的原速反应式表现，按共同的 960 局比较。只有 177,500 额外评快速、小心和高抬。[完整结果](final-choice.json)由 [verify.py](verify.py) 从 30 个闭环分卷复算。

|存档|用途|已保护的内容|
|---|---|---|
|177,500|指定里程碑、推理|210 个动作专家张量，含引导投影，配套配置与训练配方|
|180,000|原速最佳、推理|同格式推理存档|
|200,000|最终结果、继续训练|同格式推理存档，以及两张卡各自的完整训练分片|

[本机保护文件哈希](protected.json)包含三份权重及配置、两份续训分片、历史和保留记录。训练过程的原有存储策略在 177,500 和 180,000 转成推理候选时移除了优化器分片。已核查原训练目录、交接和保护目录，独立完整续训点在 100,000 与 200,000。三份权重均已在服务器独立保护，采用同盘硬链接防止后续轮转时丢失。

## 公开复现材料

- [推理专家](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fmultitask%2Fgar182-h160-177500)有五份文件，详情见[逐件清单](model-pre182.json)。基础权重为同仓库原生版本，取 model.safetensors，SHA-256 以清单 base 字段为准。按原 Sidney e49e2ab 转换后在 size_policy.json 设定 base_model、trained_from 和 gar_parent。全量加载 210 个动作专家张量，保持 160 步和 1 次去噪。
- [数据与复现目录](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar182-final)已经逐题封卷，含 cases.csv 和 benchmark.json 共 [36 件](published-final.json)，均已匿名回读。
- [运行快照](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar182-final/runtime185.zip)共 [439 项](source-files.json)，包括 385 份 Python 源码、51 份 JSON、2 份 YAML 和时序表。覆盖构造轨迹、训练、推理、预演、评测和环境版本。解包后将 HOME、FAST、COLD 对应的尖括号根路径映射到部署目录。midpoint-overrides 只用于复现 10 万步中测。RoboTwin 资源、基础模型和依赖需另按原环境准备。
- [训练抽样增量](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar182-final/sampling-final.zip)含 400 个每 500 步记录的训练损失和数据索引。根据 reuse.json 读取[中测抽样包](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar182-100k/sampling.zip)中的 65 个同内容文件，恢复 640 万次抽样计划。177,500 步已使用其中 568 万个样本。五题训练池沿用 2,713 条完整轨迹，599,683 个有效起点。
- [引导合卷](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar182-final/follow.zip)含全部 778 组引导案例、三份独立报告和累计 9,645 个模型输出。
- 30 个闭环卷按任务、更新步和风格区分。每卷 192 局，含题库、布局、文字、提案、已执行动作、状态、三机位决策帧、反应记录与每局回顾。回顾按每秒两张决策帧展示。连续录像可用逐步命令重新回放。原生成绩和自主基线另见中测，不混入终评。

## 部署事故和修复

此前部署只携带 Python 文件和相机标定，遗漏恢复动作按需读取的 eval142clock.npz。常规现场不触发该路径。抽屉遇到 61、562、1778、1895 四个现场，部分恢复无法运行。原调度重试后留下 1,139 份已完成记录，缺 13 份。

修复时核对五处已有时序表，SHA-256 都是 `3b9a483b2fb90b37d6c879fc71b4fbc5f7ec4ad1b1e4c9cc34e02e44a4630f40`。原地恢复 34 份专家时序模板并沿用已完成记录，补齐后 1,152 局均无错误。后续 [部署](../deploy182.py)和[快照](source.py)均包含时序表并校验。自动重试时间需从正常性能统计中分开。

## 如何独立核验

下载评测卷后运行 `python verify.py BENCHMARK_DIR --model INFERENCE_EXPERT_DIR`。脚本核题库与逐局记录，按任务复算成功数，验证逐件哈希及总表。模型路径可以指向 177,500 或 180,000 步。

|已归档复算，每格 192 局|177,500 原速|快速|小心|高抬|180,000 原速|200,000 原速|
|---|---:|---:|---:|---:|---:|---:|
|放入抽屉|189|190|189|185|187|185|
|交接积木|149|127|149|145|157|155|
|装罐提篮|163|172|144|167|164|163|
|双罐入盒|190|190|189|182|192|191|
|双手扫码|168|165|166|173|167|169|
|合计|859|844|837|852|867|863|

[五题同场复算](final-choice.json)显示，相比 177,500，180,000 额外成功 34 局、新增失败 26 局。200,000 额外成功 40 局、新增失败 36 局。[前两题初步结果](paired-2.json)保留用于回溯。

[服务器保护](protect.py) · [准备推理专家](prepare.py) · [实配快照](source.py) · [逐题封卷](pack.py) · [固定模型文件发布](model.py) · [评测发布及回读](publish.py) · [离线核验](verify.py)
