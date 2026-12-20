# 27k 抽屉复现环境

[回到里程碑](README.md) · [评测入口和部署差异](01_reproduce.md)

[实验索引](../00_INDEX.md) · [基座和转换](../71_SIDNEY_INFERENCE_BACKUP.md) · [环境核对脚本](env-verify.py) · [源码摘要](env-check.json) · [资产摘要与枚举顺序](env-assets.json)

2026-12-20 按实际部署核对。RoboTwin 2.0 负责物理和相机，RPent 对接环境，RLinf 和 OpenPI 训练、加载和运行 π0.5。**三个 Python 进程分别选环境，策略复用训练库，仿真单独一套。** 先区分进程，再看包名，尤其是 RLinf、PyTorch 与 SAPIEN。

## 1. 机器与 Python

实机 Ubuntu 22.04.5 LTS、x86_64、Linux 5.15.0-119-generic、NVIDIA 驱动 580.178.04，两张 H100 80GB HBM3。三个入口均为 CPython 3.11.14 独立虚拟环境，均关闭系统包继承，未使用 Conda。

|进程|环境与安装清单|关键依赖|
|---|---|---|
|训练|uv 0.12.5 建立的 [SFT 环境，382 包](env-train.txt)|PyTorch 2.11.0+cu129、Triton 3.6.0、Ray 2.57.0、rlinf-openpi 0.1.1、LeRobot 0.3.3、NumPy 1.26.4|
|策略服务|[独立 venv，96 个本地包](env-policy.txt)，通过 `.pth` 将 SFT 的 `site-packages` 放在前面|沿用训练的 PyTorch、OpenPI、Transformers。按启动参数另行指定策略 RLinf|
|仿真与执行|uv 0.13.1 建立的 [RoboTwin 环境，298 包](env-sim.txt)|PyTorch 2.7.1、CUDA runtime 12.6.77、SAPIEN 3.0.0b1、mplib 0.2.1、cuRobo 0.7.8、Ray 2.59.0、NumPy 1.26.4|

三份清单按各环境自己的 `dist-info` 导出，用于核对安装结果。策略清单须配合训练清单。CUDA 轮子、本地开发包和下述源码覆盖需要单独处理。训练环境的 SAPIEN 3.0.1 没有用于这次仿真。运行时 CUDA 工具链指向 12.9，仿真轮子自带的 runtime 另记如表。

## 2. 固定源码和资产

将本实验分支的根目录记作 `EXP`，将[已核对的基座备份](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/c2157467d1421561b8ad03e1ff072ca847071b1a)单独检出到 `BASE`。在 `BASE` 取 `vendor`、`environment` 和 `tools`，在 `EXP/exports/visual-steering-1202` 取本轮的 `training`、`ops`、`inference`。基座备份中的排序示例没有这次抽屉的五提示调度。

|角色|实机版本|对应位置|
|---|---|---|
|训练 RLinf|[实验仓库快照 4a3b2695](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/4a3b269585b1d1e26a3d1707d79c290c856750a0)，另有三份 FSDP 文件差异|实验仓库根目录及[补丁](env-rlinf.patch)|
|推理 RLinf|[Sidney 对接版本 1d015a2a](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/1d015a2aa03ec8132d8207ba47a2be3dbe1d9591)，2026-09-06|`BASE/vendor/rlinf`|
|RPent|[b407fa58](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/b407fa58f449242794a2d12f4162ba4e36b7ddc3)，2026-12-07|`BASE/vendor/rpent`|
|仿真 RLinf|0.4.0，来自 [RLinf 05379a65](https://github.com/RLinf/RLinf/tree/05379a652d260735caf3337b48711c52dd128bdf)|`BASE/vendor/rlinf-simulator`|
|实际任务与物理代码|`rlinf-robotwin-runtime==0.1.1`，[抽屉任务](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/c2157467d1421561b8ad03e1ff072ca847071b1a/vendor/robotwin-runtime/robotwin/envs/put_object_cabinet.py)|`BASE/vendor/robotwin-runtime`|
|RoboTwin 资产根目录|[RLinf_support 的 0008ae68](https://github.com/RoboTwin-Platform/RoboTwin/tree/0008ae6800df9f75fc8de7098bacb01735fd8fd2)，2026-05-19，工作树固定在该提交|`BASE/vendor/robotwin`，另装资产|

**任务代码和资产分开。** 资产仓库和运行包的抽屉任务文件一致，`_base_task.py` 与 `robot.py` 两个底层文件不同。使用运行包加载任务，在 `ROBOTWIN_ASSETS_PATH` 下找 `assets/`。用 `demo_clean`、Aloha-AgileX、头部及双腕 D435、柜体 `036_cabinet/46653`。[运行包指定的资产版本](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/c15cc97be71e35244b6605d2d84c187f8565cc4d)可作为下载起点。现场目录没有下载版本清单，因此另存了本机 502 个模型、纹理和配置文件的哈希。

**相同种子还要对齐模型枚举顺序。** 抽屉任务直接从 `glob.glob("model_data*.json")` 的返回列表中随机选模型。玩具车的现场顺序是 `[0,3,2,1,4,5]`。换文件系统后，随机索引即使相同，也可能取到另一个玩具车。校验脚本核对全部十类顺序。若有差别，在复现副本的 `get_available_model_ids` 先核对 ID 集合相同，再按 `env-assets.json` 的 `model_id_order[modelname]` 返回相同顺序。保持正式入口对模型身份和初始坐标的检查。

## 3. 两处单靠包版本无法恢复的差异

**模型源码。** 现场发行包同时登记了 `transformers==4.57.6` 和 `rlinf-transformer-openpi==4.53.2`，实际模块源码声明 4.53.2。按[原备份的恢复说明](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/c2157467d1421561b8ad03e1ff072ca847071b1a/README.md)在独立模型环境中恢复。备份的 `tools/restore_overlays.py` 以 4.57.6 的发行包为起点，读取 Transformers 上游 `dcddb970176382c0fcf4521b0c0e6fc15894dfe0` 的 177 份文件，再使用现场的 4 份覆盖文件。后四份为包入口、Gemma、PaliGemma、metrics。核查时 177+4 份与本机一致。

**训练 FSDP。** 使用实验仓库根目录干净副本。在 Linux 下从仓库根目录执行以下操作，三个文件已经匹配时跳过补丁。临时副本实测补丁应用后，三个文件的 SHA-256 与训练机一致。

```bash
cd "$EXP"
DOC="$EXP/docs/rpent_robotwin_pi05/visual_steering_20261202/drawer192"
git apply --check "$DOC/env-rlinf.patch"
git apply "$DOC/env-rlinf.patch"
python "$DOC/env-verify.py" --sft-repo "$EXP"
```

该补丁记录梯度范数零值复用和延后读取损失两个可选开关。重开训练的实际配置是两者均关、`cast_forward_inputs: true`。仓库根目录已支持最后这项。旧的 `training/upstream` 文件夹中 `fsdp.py` 缺少读取这个参数的一行，勿直接整目录覆盖。

## 4. 启动和复核

- [训练](../../../../exports/visual-steering-1202/ops/cabinet_stages.py)优先导入 `training` 和训练 RLinf 根目录。设置 `RLINF_CODE_WORKING_DIR` 为训练仓库、`RLINF_PATH_ENV_MERGE_MODE=override`、`JAX_PLATFORMS=cpu`、`XLA_PYTHON_CLIENT_PREALLOCATE=false`。使用两卡 FSDP，单卡 16，总批量 32。
- [模型服务](../../../../exports/visual-steering-1202/ops/cabinet_policy73.py)先加载 RPent 前端与 OpenPI 环境，`--rlinf-repo` 指向 `BASE/vendor/rlinf`。`CABINET_BATCH_MODE=fixed16`，每条提示路线单独补齐为 16，推理后只返回实际请求数。
- [仿真](../../../../exports/visual-steering-1202/ops/size_runtime.py)独立启动。优先用运行包与仿真 RLinf，再挂载 RPent、实验的 `inference` 和 `training`。设置 `RPENT_CAPTURE_CAMERAS=policy3`、`RPENT_RAY_SPP=32`、`RPENT_LAZY_CUROBO=1`，OMP、OpenBLAS、MKL 各 1 个线程，文件句柄上限提到 8192。CUDA 与 Vulkan 都绑定本次分配的物理卡。原机器使用 5、6 号卡和对应的 Vulkan 配置。迁移时重新指定本机卡号、路径和显卡配置。

准备好资产后执行。只有核对单个组件时，可以只传该项。

```bash
python "$DOC/env-verify.py" --sft-repo "$EXP" --sft-env "$SFT_SITE" \
  --policy-repo "$BASE/vendor/rlinf" --rpent "$BASE/vendor/rpent" \
  --sim-env "$SIM_SITE" --asset-root "$BASE/vendor/robotwin" \
  --assets "$ROBOTWIN_ASSETS_PATH"
```

`SFT_SITE`、`SIM_SITE` 分别是模型和仿真环境安装库的 `site-packages`。若仿真直接用两套 `vendor` 源码而非安装包，单独使用[备份清单](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/c2157467d1421561b8ad03e1ff072ca847071b1a/environment/sources.json)核对这两个目录，此处省略 `--sim-env`。

本机运行以上检查，26 份核心源码和配置、502 份资产、10 类枚举顺序全部通过。另对旧备份核到 OpenPI 67 份、仿真 RLinf 816 份、RoboTwin 运行包 700 份源文件，以及推理 RLinf 775 份、RPent 108 份、RoboTwin 资产仓 101 份 Python/YAML 文件，与本机对应文件一致。[核查范围](env-check.json)
