# 146 · 从部署文件还原一步 GAR 48k

[返回里程碑](93_milestone146.md) · [环境核验](runtime146/environment.json) · [权重、输入与评测文件校验](runtime146/files.json) · [实际配方](runtime146/recipe146.json) · [完整训练参数](runtime146/training146.yaml)

## 1　用已有记录复看案例

只需 Python、NumPy 和有权限的评测 ZIP。下载数据集的 `evaluation/gar143-one-261222`，目录内保持原文件名。在本文所在目录执行以下命令，变量分别指向该目录、临时工作目录和希望放网页的目录。

```bash
python case146.py build "$ARCHIVES" "$WORK"
python build146.py "$WORK" "$OUTPUT/gar146"
python -m http.server 9146 --bind localhost --directory "$OUTPUT/gar146"
```

访问本机 9146 端口，在地址末尾加 `#48k` 直接打开十个重点案例，加 `#48-1692` 定位单局。也可以直接打开生成的 `gar146.html`。点不同引导窗口查看目标、实际生成和已执行时刻，三个画面共用动作步轴。一段已结束的录像停在最后一帧。曲线用逐步状态，图像按实际录制时刻取帧。

[提取器](case146.py)按初景和权重建立配对，读取自主、反应式和固定四点三路记录。用 [sheet146.py](sheet146.py) 读取生成的 `cases146.json` 可重建[逐局表](96_episodes146.md)。已从打包 ZIP 独立构建，65 个案例按编号逐一相符，录像时间索引与曲线数据相同。在线版逐页验证了 195 段录像，单文件版抽查两组。

## 2　环境和源码

- Ubuntu 22.04，Linux 5.15.0-119-generic，NVIDIA 580.178.04，双 H100 80 GB。Python 3.11.14，三个独立 venv。[训练 382 包](../drawer192/env-train.txt)、[策略 96 包](../drawer192/env-policy.txt)、[仿真 298 包](../drawer192/env-sim.txt)与这次部署排序后哈希一致。训练用 PyTorch 2.11.0+cu129，仿真用 SAPIEN 3.0.0b1。
- 训练工作树记录的 HEAD 为 `553c35540d491cdd418a74ee24a4b056abfa6b84`。按本轮[环境回执](runtime146/environment.json)和[文件摘要](../drawer192/env-check.json)定位实际运行版本。沿用[底层环境说明](../drawer192/02_environment.md)的推理 RLinf、RPent、RoboTwin 和资产。任务执行包为 `rlinf-robotwin-runtime 0.1.1`，资产仓工作树为 RoboTwin `RLinf_support` 的 `0008ae68`，两者分开加载。核对 26 份关键文件、502 份资产和 10 组枚举顺序，全部相符。
- [源码索引](runtime146/sources.json)中 243 份文件，226 份直接引用同一 Git 修订中已有源码，17 份补入运行版本。`g/` 表示本文所在目录，`e/` 表示仓库内 visual-steering-1202 导出目录，`r/` 表示 runtime146。还原时保留原文件行尾。242 份还原到原部署字节，另 1 份[队列公共代码](runtime146/ops/size_experiment_queue.py)用环境变量 `GAR_NATIVE` 和 `GAR_TRAIN_PYTHON` 代替两处机器路径。
- [还原器](restore146.py)生成一个新目录。带数据参数时共恢复 252 份文件，包括验收回执、配置、34 条参考轨迹形成的进度表、192 个初景和指令、监督窗口。另行准备环境、模型和资产。

```bash
python restore146.py "$DEPLOY" --data "$GAR108"
G="$DEPLOY/size-ranking-1207/cabinet-priority/gar117"
python load143.py "$GAR108" "$G/train143/mix143.json"
```

`GAR108` 指向公开数据集根目录。保留 `SHA256SUMS` 和 `reproduction/gar143-one-261222` 子目录。[load143.py](load143.py)校验文件，按六个 LeRobot 数据根重写路径，保留原始采样顺序。不要将恢复后生成的目录覆盖到正在训练的作业。

## 3　权重与评测入口

[48k 指引模型](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fput_object_cabinet%2Fgar143-one-48000)用原 Sidney e49e2ab 权重的 [RLinf 原生转换](../71_SIDNEY_INFERENCE_BACKUP.md)，再加载 210 个训练张量。推理权重 SHA-256 为 `76d2d4aafd06509877de233b4d518a0498c7575911144250799965cd4edfa037`。将仓中 48k 子树按原层次放入 `gar143-one/checkpoints/global_step_48000`，保留其下的 `actor/model_state_dict/full_weights.pt`。在本机副本中将 `size_policy.json` 的 `base_model` 和 `trained_from` 指向原生转换目录，`gar_parent` 指向自主父权重的 `global_step_50000`。核对基座与父权重摘要见文件清单。

配好本机 `ops/size_runtime.py`、模型目录和各进程解释器。使用[单权重入口](plan48_146.py)只生成计划，检查权重哈希、初景数、任务和每路队列。原部署上已验证生成 6 × 192 局。完整执行才加 `--run`，输出使用另一个空路径。

```bash
python plan48_146.py "$DEPLOY" "$MODEL48" "$NEW_PLAN"
```

[实际评测入口](runtime146/eval143/eval142.py)绑定 [group141](group141.py) 和[反应式预演](runtime146/eval143/reactive142.py)。48k 次序是自主、反应式、固定上限 1、2、3、4 点。8 路各 24 个初景，单次生成 50 步，最多 700 步，首次官方达标即结束。自动归档 `review142.mp4`、帧步映射、原始提案、执行命令、决策与状态。需要原 19 组时用 [run143.py](run143.py) 中的三权重选择顺序，额外的旧规划器仅在最后一步权重上运行。

## 4　训练与数据处理

[数据结构](dataset143.md) · [正常示教标注](label114.py) · [旧恢复标注](pool140_index.py) · [新增 19 例](route142.md) · [一致性审计](audit143.py) · [实际取样](runtime146/train143/train142_data.py)

- 50 条正常示教、39 条旧恢复、19 条新恢复共 27,966 个存储帧。三个来源各 13,460、5,363、1,245 个有效起点。按 20,068 个起点等概率抽样。50k 步合计 160 万个窗口，三组分别抽到 1,072,709、428,078 和 99,213 个。恢复前和交还后的无效区间不计损失。
- 从自主 50k 开始，冻结图文网络。动作专家、动作接口和时间嵌入共 693,422,112 个参数，引导标记投影再加 14,336 个。未使用单独蒸馏。对每个有效窗口在噪声中填入同段真实目标并标记掩码。设混合输入为 y，专家动作是 a，模型输出 v。[训练代码](runtime146/train143/train142_worker.py)在 t=1 拟合 y−a，等价于让 y−v 逼近 a。有效 14 维均受监督。推理一步生成 y−v，最后不强制写回。因此可以直接检查模型有没有按时开爪。
- 双卡 FSDP，32 样本，每卡 16，FP32 主权重与梯度归约，BF16 计算参数，4 个供数进程。AdamW 学习率 2.5×10⁻⁵，最低 2.5×10⁻⁶，预热 1,000 步。保留优化器内部 30,000 步字段，实际训练由 runner 的 50,000 步决定。模板中的通用模型参数仍有 10 步，实际推理入口显式使用 1 步。
- [已部署驱动](runtime146/driver/size_entry.py)加载 One143。原[启动器](runtime146/train143/train142.py)从上一段作业生成配置，依赖其作业目录和 finished.json。独立复用可从 [training146.yaml](runtime146/training146.yaml)还原，按本机替换 PYTHON、DEPLOY、JOBS、GAR108、NATIVE 占位路径，将 `templates/windows.json` 对应到配置中窗口清单。将展开后的配置命名为 `size_ranking.yaml`，复制到独立的 driver 目录，与还原的 `size_entry.py` 和 `acceptance_driver.py` 同级。使用启动器中相同的 PYTHONPATH、Ray 工作目录、设备映射和驱动参数。新机器应先复核基础环境和数据，重建缓存。

## 5　加速分别省在哪里

|位置|本轮实际使用|记录|
|---|---|---|
|训练反向|保留 12 层激活以减少重复计算，原批量保持|50k 总用时约 5 小时 43 分，末段计算约 0.362 秒/步|
|重复读取示教|[混合缓存](runtime146/train143/train142_cache.py)复用图像特征和冻结图文前缀，正常、旧恢复、新恢复分开寻址，双卡共享|20,068 个起点，冲突 0|
|每 500 步保存|基座只读，另存动作网络和标记层，最新完整续训状态单独保留|单份推理约 2.58 GiB，完整续训约 7.75 GiB|
|评测建场|同初景跨档复用显示场景，直接同步物理场景的显示节点和腕相机，物理独立重建|48k 新建 192 次中位 8.07 秒，复用 960 次中位 0.60 秒|
|模型推理|一步生成，同权重跨档常驻服务，仅复用输入相同的请求|48k 加载约 75 秒，仅需一次|

19 组合计约 4 小时 57 分，平均每组 15 分 39 秒。上一版 15 组平均 27 分 32 秒，本轮平均耗时少约 43%。两轮同时改变去噪步数、显示复用和调度。48k 单局执行中位数，自主 25.23 秒、反应式 39.19 秒，反应式多做了物理预演与重新生成。后续提速可优先拆分预演。保留原分辨率、相机、物理参数及成功标准。
