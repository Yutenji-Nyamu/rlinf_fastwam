# 27k · 从下载到复评

[里程碑](README.md) · [环境和源码](02_environment.md) · [推理证据](05_review.md) · [配置与评测入口](run128.py)

## 1. 准备模型与代码

1. 下载[模型目录](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/joint113-256-adamw-place36000-retry40000-prevent22500-reopen27000)，修订取 [model128.json](model128.json) 的 `revision`。下文 `PKG` 指直接含 `size_slots.json` 的目录。只做推理可跳过 `parents/` 和 `evidence/`。
2. 同仓根目录取原始 SidneyXie 多任务模型，原作者版本 `e49e2ab6c11f07511573b67261bd129e88d0a416`。按[基座转换说明](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/c2157467d1421561b8ad03e1ff072ca847071b1a/environment/RUN.md)还原为 OpenPI 目录 `NATIVE`，包含 `conversion_manifest.json` 和 `physical-intelligence/robotwin/norm_stats.json`。保留原图像预处理、关节定义与归一化。
3. 按[环境说明](02_environment.md)准备独立复现副本。`EXP` 指当前实验 Git 仓库，`DOC` 指本页目录。在配置机器路径前，先对照[实际部署指纹](code128.json)。在本次实验树的**干净副本**上复原四份差异，已匹配时跳过。另有训练 RLinf 的三份 FSDP 文件见环境说明。

```bash
cd "$EXP"
DOC="$EXP/docs/rpent_robotwin_pi05/visual_steering_20261202/drawer192"
git apply --check "$DOC/code128.patch"
git apply "$DOC/code128.patch"
python - "$DOC/code128.json" <<'PY'
from pathlib import Path
import hashlib, json, sys
root = Path("exports/visual-steering-1202")
links = json.loads(Path(sys.argv[1]).read_bytes())
for rel, target in links.items():
    body = (root / rel).read_text(encoding="utf8").rstrip().encode()
    if hashlib.sha256(body).hexdigest() != target:
        raise ValueError(rel)
print("Verified deployed files", len(links))
PY
```

`WORK` 指原部署布局。放入 `exports/visual-steering-1202` 下的 `training/`、`inference/`、`ops/`、`public/`，另放入 `rlinf/` 指向训练仓库根目录，`rpent/` 指向 RPent 源码。`PY` 为 SFT Python，`RUN` 为新建的实验输出根目录。以下命令使用绝对路径，输出子目录由脚本创建。

## 2. 绑定与预检

```bash
export CABINET_BATCH_MODE=fixed16
"$PY" -B "$DOC/run128.py" bind --work "$WORK" --package "$PKG" \
  --base "$NATIVE" --out "$RUN/bank"
"$PY" -B "$DOC/run128.py" check --work "$WORK" --bank "$RUN/bank" --out "$RUN/check"
```

`bind` 核对原基座版本、归一化文件、五份权重的 SHA-256、步号和路由，写出本机加载路径，在 CPU 试载提示表。`check` 核对协议并生成临时推理入口，不加载完整模型或启动 GPU。两项均已在原部署的隔离输出目录验证。

**换机器时要重设的内容。** [启动器](../../../../exports/visual-steering-1202/ops/size_runtime.py)中的部署根、Python、`inference-environment.json`、`inference/agent_monitor_smoke_argv.json`、CUDA / Vulkan 卡绑定、画面录制和初景校验路径按本机填写。策略和仿真解释器分开。原 5、6 号卡的图形配置、设备标识、服务路径属于部署侧参数。移植到其他卡号需同步适配启动器和脚本中的卡号检查。检查 [192 局指令表](../../../../exports/visual-steering-1202/public/cabinet-train-origin192-v1.json) 与 [summary.json](summary.json) 中的 cohort 一致。

## 3. 完整评测

在已还原的双卡环境中使用新输出路径。

```bash
"$PY" -B "$DOC/run128.py" evaluate --work "$WORK" --bank "$RUN/bank" --out "$RUN/replay"
```

脚本调用[原 113 版 workers 和 audit](../../../../exports/visual-steering-1202/ops/cabinet_train113.py)，按[正式评测队列](../../../../exports/visual-steering-1202/ops/size_experiment_queue.py)执行，结果位于 `replay/eval/*/formal/A`，汇总为 `replay/audit.json`。直接启动历史 `size_eval_episode.py` 会漏掉 113 版对空拉和撤臂的处理。

|变量|本次值|
|---|---|
|任务与判分|`put_object_cabinet`，`demo_clean`，正式 A，固定 192 个初景和指令，原生首次成功即止，上限 700 步|
|并发与数值批量|每卡最多 48 路环境，按当前提示组合分组，[策略服务](../../../../exports/visual-steering-1202/ops/cabinet_policy73.py)每次补齐至 16 再推理|
|模型输入与输出|头部和双腕、14 维状态、指令、所选提示，10 次去噪，每次给出 50 × 14 个控制值，可提前打断|
|随机性|对 `任务名:种子:本局调用序号` 做 SHA-256，取前八字节大端整数模 `2**63-1`，序号从 1 开始|
|加速|独立物理与批量推理服务、延迟加载 cuRobo、只取三台策略相机。逐局重跑，未使用整局成绩复用、轨迹画面复用、低清替换或 SpatialRT|

[具体调度](../../../../exports/visual-steering-1202/ops/cabinet_route112.py)在[基础恢复路由](../../../../exports/visual-steering-1202/inference/cabinet_route75.py)上加入右手空拉判断和防推撤臂。70、819、964 先执行 16 步退让，再取新画面。右手首次闭爪后已经后撤超过 5 cm，双爪闭合、左手双指仍接触物品、抽屉此前没有打开且位移不足 2.5 cm 时，空闲的槽 2 才接手重开，每局至多一次。恢复时读取 `[恢复提示, task]`，完成后交还 `[task]`。

核对时先看初景、指令和每次提示顺序，再从首个不同的动作块比对噪声、图像和实际执行区间。原始核验样例见[逐组成绩](../239_DRAWER_192.md)。
