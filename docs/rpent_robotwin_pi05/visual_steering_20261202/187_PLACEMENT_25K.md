# 抽屉放置纠偏 25k · 固定批量 184/192

[ModelScope 推理目录](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/placement75-256-adamw-step25000) · [下载校验回执](placement-25k-public.json) · [六组对照](186_SIM_PROGRESS.md) · [三池数据](175_DRAWER_POOLS.md)

**选定的是放置纠偏新增 25,000 步的最终存档。** 运行时保留任务 50k 和旧重抓 46.5k，调度用 `cabinet-placement75`。同一调度下，旧回中 44.5k 成功 181 局，换成这份放置提示后成功 184 局。新增 563、1008、1176、1954，失去 1519。放置提示触发 10 局，成功 9 局。另一次旧重抓在动态批量下也有 184 局成功，使用的是另一套配置。

## 需要哪些文件

[同一公开仓库](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup)的版本为 `94cb16dd1766db1f651d656d7fbf4c47d291b1e0`。下列五项均已在库。

|内容|是否需要单独下载|用途|
|---|---|---|
|[SidneyXie π0.5 原始基座](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files)|已有对应转换版即可复用|按[基座说明](71_SIDNEY_INFERENCE_BACKUP.md)转换成 RLinf 格式，原始版本 `e49e2ab6c11f07511573b67261bd129e88d0a416`|
|[槽 1 任务 50k](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/slot1-256-adamw-step50000)|已内含，无需单下|所有推理常驻|
|[重抓 46.5k](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/regrasp-256-adamw-step46500)|需要|首抓被推走或抓空，切到重抓|
|[旧回中 44.5k](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/recenter-256-adamw-step44500)|无需下载|放置提示的初始化和旧对照|
|[新放置 25k](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/placement75-256-adamw-step25000)|需要|下载本次发布目录。含任务表和放置表，`size_prompt.pt` 为 6,293,893 字节，约 6 MiB|

本次只新增选定放置提示及推理说明和轻量结果。公开下载核对了新目录 5 个文件及旧提示的权重与配置。冻结任务表与原槽 1 逐值相同，CPU 加载器验证三种路由的图文端、动作端均一致。基座本次按远端文件大小和 SHA-256 核对。[归档代码](../../../exports/visual-steering-1202/ops/publish_cabinet_placement93.py)

## 如何执行

- [入口](../../../exports/visual-steering-1202/ops/cabinet_iteration75.py)使用 [192 个固定场景与指令](../../../exports/visual-steering-1202/public/cabinet-train-origin192-v1.json)，条件 A，原生三相机，无 RPent。模型每次输出 50 个动作，去噪 10 步，最多 700 个动作。每卡 48 个场景，模型按提示组合分组，数值宽度固定为 16，末尾补齐后只用真实请求的输出。噪声由任务名、场景种子与调用序号按 SHA-256 决定。[批量入口](../../../exports/visual-steering-1202/ops/cabinet_policy73.py) · [动作执行](../../../exports/visual-steering-1202/inference/size_eval_episode.py)
- 默认只读 `task`。发生[首抓失败](../../../exports/visual-steering-1202/inference/cabinet_regrasp_slots.py)且物品仍可恢复时，使用 `regrasp + task`，稳定抬升且抽屉打开后交回任务提示。
- 持物阶段根据[空间误差和松爪意图](../../../exports/visual-steering-1202/inference/cabinet_judge75.py)及[CPU 物理预演](../../../exports/visual-steering-1202/ops/cabinet_preview75.py)判断放偏、搬运弹出或对准后滑出风险。触发时打断当前动作计划，使用 `recenter + task` 到终局。这里的 `recenter` 是[调度器](../../../exports/visual-steering-1202/inference/cabinet_route75.py)保留的表名，实际加载新放置 25k。两份恢复提示互斥。未加载新重抓或防推落提示。

## 复现命令

对应[代码版本 35615e6](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/35615e6d4814c1e6da493be95a2788df2475faae/exports/visual-steering-1202)。在已部署的深圳 1 环境、使用原调度解释器、5 和 6 卡轮到评测时，从部署根目录运行。基座预先按[转换说明](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/c2157467d1421561b8ad03e1ff072ca847071b1a/environment/RUN.md)准备。`q.BASE` 指向该转换版。以下示例单独创建工作目录，不覆盖原档、不改队列状态。另机部署先配置 [size_runtime](../../../exports/visual-steering-1202/ops/size_runtime.py) 中的模型路径、运行环境和卡位。

```bash
export CABINET_BATCH_MODE=fixed16
PYTHONPATH="$PWD/ops:$PYTHONPATH" python -B - <<'PY'
import hashlib, json, tempfile, urllib.request
from pathlib import Path
import size_experiment_queue as q
from cabinet_sweep73 import launch

root = Path(tempfile.mkdtemp(prefix="drawer-25k-", dir=Path.cwd()))
print(root, flush=True)
base = q.BASE.resolve(strict=True)
assert (base / "model.safetensors").is_file()
url = ("https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/"
       "resolve/94cb16dd1766db1f651d656d7fbf4c47d291b1e0/prompts/put_object_cabinet/")
banks = {
    "placement75-256-adamw-step25000": "c0f528ee8058589437021b64c7efca45b074464027cbbd828a9c67ab58b6c0b6",
    "regrasp-256-adamw-step46500": "6408c5b61bf077f2ad1f5868b8edb22d942d77ac9655d75c96002de0d0d3b46f",
}
model = root / "placement75-256-adamw-step25000"
for folder, sha in banks.items():
    path = root / folder
    path.mkdir()
    for name in ["size_prompt.pt", "size_policy.json"] + (["size_slots.json"] if path == model else []):
        raw = urllib.request.urlopen(url + folder + "/" + name, timeout=90).read()
        if name.endswith(".pt"):
            assert hashlib.sha256(raw).hexdigest() == sha
            (path / name).write_bytes(raw)
        else:
            q.save(path / name, dict(json.loads(raw), base_model=str(base)))
q.OUT = q.STATE = root / "run"
q.EVALUATION = q.OUT / "episodes"
q.save(q.OUT / "capacity-A.json", {"chosen": 48})
q.start_service = launch
label = "cabinet-placement75-final-25000" + q.CABINET_PROTOCOL
score = q.evaluate(label, model, "A", "formal")
print(score["success"], score["n"])
PY
```

`size_slots.json` 用相对路径读取同级重抓目录。三个配置中的 `base_model` 需指向同一个转换版基座。只读取这两个 .pt 文件中的有效表，推理不需要训练优化器状态。
