# 抽屉放置纠偏 36k · 固定批量 185/192

[ModelScope 放置 36k](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/placement75-256-adamw-step36000) · [下载校验回执](placement-36k-public.json) · [六组同协议成绩](205_DRAWER_40K_UPDATE.md) · [三池训练数据](175_DRAWER_POOLS.md)

**2026 年 12 月 18 日。π0.5 + 旧槽 1 任务 50k 常驻。槽 2 按现场切到旧重抓 46.5k 或新放置纠偏 36k，两者互斥。** 本组没有加载迭代版重抓与防推落。调度器为 `cabinet-placement75`，评测名为 `cabinet-placement75-early-36000-cabinet-train-origin192-v1`，条件 A，无外部 agent 介入。36k 是放置迭代 40k 的 90% 存档，由旧回中 44.5k 初始化。同一调度从[放置 25k](187_PLACEMENT_25K.md)切到 36k，仅替换放置权重。原 184 个成功场景全部保留，新增手机 1519。

## 下载哪些文件

[既有公开模型仓库](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup)固定版本 `89032489792587f5eec33c4ca3196ad18d86e4aa`。

|内容|运行所需文件|
|---|---|
|[原始多任务基座](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files)|使用[转换后的 π0.5](71_SIDNEY_INFERENCE_BACKUP.md)。来源版本 `e49e2ab6c11f07511573b67261bd129e88d0a416`。|
|[旧任务 50k](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/slot1-256-adamw-step50000)|放置文件内已含冻结的 `task`，无需单独取。|
|[旧重抓 46.5k](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/regrasp-256-adamw-step46500)|同级目录取 `size_prompt.pt` 和 `size_policy.json`。读取 `guide`。|
|[新放置 36k](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/placement75-256-adamw-step36000)|取 `size_prompt.pt`、`size_policy.json`、`size_slots.json`。后者的表名 `recenter` 绑定这里的 `guide`。旧回中 44.5k 仅用于训练初始化和对照。|

本次新增一个 6,293,893 字节的提示存档、两份相对配置、评测摘要和说明，并在模型仓首页追加入口。未传其他存档与优化器。已匿名下载新目录五个文件，SHA-256 和正式版本逐一匹配。原基座按云端文件尺寸与哈希复核。槽 1 两端张量和归档副本逐值一致，CPU 读回三种提示组合均通过。

## 实际如何切换

1. 正常执行只用任务提示。[首抓监控](../../../exports/visual-steering-1202/inference/cabinet_regrasp_slots.py)逐动作观察。初抓前横移达到 6 cm 或闭爪空抬，下一处 50 步边界若物品尚未跌出桌面，切旧重抓。双指持续接触、抬升 12 cm、抽屉实际行程至少 12.5 cm 后交回任务提示。
2. [放置监控](../../../exports/visual-steering-1202/inference/cabinet_judge75.py)在持物抬升超过 8 cm 且抽屉拉开后，结合左右、前后偏差和接下来的开爪动作判断放偏。对搬运弹出和松爪滑出，使用[当前动作块的 CPU 预演](../../../exports/visual-steering-1202/ops/cabinet_preview75.py)。[调度器](../../../exports/visual-steering-1202/inference/cabinet_route75.py)触发纠偏时立即打断，放置提示加任务提示直到终局。若在块起点就否决一份提议，复用原观测和该次噪声重新规划。
3. [原生评测](../../../exports/visual-steering-1202/inference/size_eval_episode.py)固定[192 个场景和指令](../../../exports/visual-steering-1202/public/cabinet-train-origin192-v1.json)，三相机、每卡 48 局。按路由合批，[宽度固定 16](../../../exports/visual-steering-1202/ops/cabinet_policy73.py)，缺项补末行并丢弃补齐输出。每次 10 步去噪、预测 50 个动作，每局上限 700。噪声按任务名、场景种子和从 1 开始的调用序号共同确定。

### 从执行记录反查

192 局执行日志中三类动作块分别为 1,077、55、12 个，1,144 条噪声种子全部重算一致。另有 2 次块起点提议被否决。下表按局互斥统计。

|实际用到的槽 2|成功|种子或说明|
|---|---:|---|
|未用|172/176|仅任务提示|
|仅重抓|3/6|70、929、940、964、1242、1895|
|仅放置|8/8|223、563、1097、1471、1519、1805、1842、1954|
|先重抓再放置|2/2|1008、1176|
|合计|185/192|失败 70、281、819、877、892、940、964|

以 1008 为例，第 50 步触发重抓，第 269 步抬稳交回任务，第 347 步发现即将放偏，切放置纠偏并成功。10 个放置接手事件分为 6 次放偏、3 次释放风险与 1 次搬运风险。扣除放置恢复示范来源后 175/182，详见[统计](drawer-105.json)。

## 续训是否使用已上传三池

已复核[三路数据版本](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Put-Object-Cabinet-Regrasp-261214/files?path=iterations/261216)。共用 50 条完整示教，三路各自有 50 条关键区间清单和 11、12、6 条恢复轨迹，依次对应放置纠偏、重抓迭代、防推落。12 月 18 日重查公开仓 88 个版本文件，逐项比对训练清单中的区间与轨迹，确认 50 份原始及 29 份恢复 Parquet 的远端哈希，并回读各路校验表与元数据。训练从 25k、30k 续至 40k 沿用这些清单，无需复制数据。重建方法与抽样见[三池归档](175_DRAWER_POOLS.md)。

## 复现命令

对应[代码版本 9a3c35f](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/9a3c35fe045280cfbf8e9bba24d6285555e7b506/exports/visual-steering-1202)。在已部署的深圳 1 环境、使用原调度解释器、5 和 6 卡轮到评测时，从部署根目录运行。基座预先按[转换说明](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/c2157467d1421561b8ad03e1ff072ca847071b1a/environment/RUN.md)准备。`q.BASE` 指向该转换版。以下示例单独创建工作目录，不覆盖原档、不改队列状态。另机部署先配置 [size_runtime](../../../exports/visual-steering-1202/ops/size_runtime.py) 中的模型路径、运行环境和卡位。

```bash
export CABINET_BATCH_MODE=fixed16
PYTHONPATH="$PWD/ops:$PYTHONPATH" python -B - <<'PY'
import hashlib, json, tempfile, urllib.request
from pathlib import Path
import size_experiment_queue as q
from cabinet_sweep73 import launch

root = Path(tempfile.mkdtemp(prefix="drawer-36k-", dir=Path.cwd()))
print(root, flush=True)
base = q.BASE.resolve(strict=True)
assert (base / "model.safetensors").is_file()
url = ("https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/"
       "resolve/89032489792587f5eec33c4ca3196ad18d86e4aa/prompts/put_object_cabinet/")
banks = {
    "placement75-256-adamw-step36000": "1a92d5442398a25661e7afef2619dec91e721a32bf9f9374bdf60f062451270d",
    "regrasp-256-adamw-step46500": "6408c5b61bf077f2ad1f5868b8edb22d942d77ac9655d75c96002de0d0d3b46f",
}
model = root / "placement75-256-adamw-step36000"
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
label = "cabinet-placement75-early-36000" + q.CABINET_PROTOCOL
score = q.evaluate(label, model, "A", "formal")
print(score["success"], score["n"])
PY
```

`size_slots.json` 用相对路径读取同级重抓目录。三个配置中的 `base_model` 需指向同一个转换版基座。只读取这两个 .pt 文件中的有效表，推理不需要训练优化器状态。
