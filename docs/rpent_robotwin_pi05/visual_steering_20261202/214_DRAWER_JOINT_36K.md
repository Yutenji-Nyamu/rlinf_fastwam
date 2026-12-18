# 抽屉 · 全 36k 归档与两组补测

[ModelScope 四份权重与配方](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/joint93-256-adamw-step36000) · [下载校验回执](joint109-public.json) · [14 组逐局结果](joint109-scorecard.json) · [失败接管与物理复查](215_DRAWER_CASES.md) · [三池数据](175_DRAWER_POOLS.md)

**指定归档是全 36k 的 187/192。补测最高为 188/192。** 此页保留原发布。用户随后指定的[最高组合已另存 ModelScope](217_DRAWER_BEST188.md)。2026 年 12 月 18 日 17 时 51 分，补测完整退出，返回码 0。三项训练各三组、三组联合与两组补测合计 14 组、2,688 局。每组均核对正式 A 组的 192 份终局和请求实际数值宽度 16。

## 加载的四份提示

|相对路径|含义|步数|作用|
|---|---|---:|---|
|task|旧槽 1 任务提示|50k|常驻|
|regrasp|新槽 2 重抓|36k|首抓失手后重试，抬稳再交回|
|recenter|新槽 2 放置纠偏|36k|柜沿受阻、放偏或搬运风险|
|prevent|新槽 2 防推落|36k|预演发现首抓推落风险后接手|

仓库固定修订 `245ce7f146ad0b5580d47256c210eaf4ff03750b`。主目录的 size_slots.json 绑定四个相对目录，子目录内各有 size_prompt.pt 和 size_policy.json。所有 11 个文件均从 ModelScope 回读，逐一比对 SHA-256。槽 1 在三个恢复文件内的副本逐值相符。用推理加载器逐条切换四种组合，核对图文与动作两侧张量。评价摘要和基座哈希见 evaluation.json。未上传优化器、原始回放或其他权重。

## 调度与评测

同一多任务 π0.5、任务 50k、场景、指令和按策略调用次序确定的噪声。5、6 卡各 48 路，数值批量固定 16，每次 50 步、10 次去噪，每局至多 700 步。使用[联合调度](../../../exports/visual-steering-1202/inference/cabinet_route75.py)和[预演](../../../exports/visual-steering-1202/ops/cabinet_preview75.py)。开局任务槽单独运行。首两块可预演推落，检测到异常则按触发时刻打断。重抓或防推落接手时不叠加放置。持物抬起、抽屉已拉开后，再按实际状态和下一段动作决定是否调用放置纠偏。同局可以先后用两种恢复，任一时刻最多启用一份。未使用跨评测的整局成绩或原图复用。

|放置 / 重抓 / 防推落，千步|成功|主要变化|
|---|---:|---|
|40 / 40 / 40|185|三份最终|
|32.5 / 38 / 34.5|186|各自最低损失|
|36 / 36 / 36|187|比[旧重抓配放置 36k](206_PLACEMENT_36K.md)增加 281、940，零损失|
|36 / 40 / 40|187|比全 40k 增加 1519、1954|
|36 / 40 / 34.5|188|只换上一行防推落，再救回 877|

[补测程序](../../../exports/visual-steering-1202/ops/cabinet_mix108.py)调用[原版评测](../../../exports/visual-steering-1202/ops/cabinet_iteration75.py)。877 在第 35 步转防推落，第 240 步交回，第 292 步切放置，第 335 步成功。其他四个失败场景的后续接管实测单列，未改写正式结果。

## 已部署环境中的复现入口

[运行源码版本](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/8ae2d21d1d58240b7edd9c80783e76083f60b20b/exports/visual-steering-1202) · [基座转换](https://github.com/Yutenji-Nyamu/rlinf_fastwam/blob/c2157467d1421561b8ad03e1ff072ca847071b1a/environment/RUN.md)。以下命令使用独立输出目录，先核云端校验值，再改本机基座路径。实际归档核验跑到四条路由加载，成绩来自此次正式 192 局。

```bash
export CABINET_BATCH_MODE=fixed16
PYTHONPATH="$PWD/ops:$PYTHONPATH" python -B - <<'PY'
import hashlib, json, tempfile, urllib.request
from pathlib import Path
import size_experiment_queue as q
from cabinet_sweep73 import launch

root = Path(tempfile.mkdtemp(prefix="drawer-joint36-", dir=Path.cwd()))
print(root, flush=True)
base = q.BASE.resolve(strict=True)
assert (base / "model.safetensors").is_file()
url = ("https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/"
       "resolve/245ce7f146ad0b5580d47256c210eaf4ff03750b/prompts/put_object_cabinet/joint93-256-adamw-step36000/")
model = root / "cabinet-joint93-early-36000-36000-36000"
files = {
    "size_slots.json": "d00f231a54c30f2886ed3ca8ca05d128a318a8c936a41164e870a47cc39b81f7",
    "README.md": "a51ba787920adcaf11f5eec9f3faf90559493d6d60d4590601fc11940ede4ff0",
    "evaluation.json": "ccd4277ecd1d6439ed4ba32b8f280087dd4d8f547d697409acf770bec40bd18d",
    "recenter/size_policy.json": "2bcc698509ec6ed5c0b55df141b78651c6479ded6c43f9333e395058b47e45fb",
    "recenter/size_prompt.pt": "1a92d5442398a25661e7afef2619dec91e721a32bf9f9374bdf60f062451270d",
    "prevent/size_policy.json": "2bcc698509ec6ed5c0b55df141b78651c6479ded6c43f9333e395058b47e45fb",
    "prevent/size_prompt.pt": "862944167206f0e2352b9a66d12505f9bffcd3a703d061ff53bf63c9e06bfeef",
    "regrasp/size_policy.json": "2bcc698509ec6ed5c0b55df141b78651c6479ded6c43f9333e395058b47e45fb",
    "regrasp/size_prompt.pt": "adaff61825bcb6389e8a1773fba7280cedee2ebf3f103cfcbb9ca3dd424bd84e",
    "task/size_policy.json": "c918d8a98242551ee36e21b0ea714dc879737f50e5eaeba5670f0b114ffefd87",
    "task/size_prompt.pt": "8a9e0a2ada9d052d9cf79ac13892299ebbe5e30c287ed64df56b0d6128d70a6a"
}
for rel, sha in files.items():
    raw = urllib.request.urlopen(url + rel, timeout=90).read()
    assert hashlib.sha256(raw).hexdigest() == sha, rel
    path = model / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name in ("size_policy.json", "size_slots.json"):
        q.save(path, dict(json.loads(raw), base_model=str(base)))
    else:
        path.write_bytes(raw)
q.OUT = q.STATE = root / "run"
q.EVALUATION = q.OUT / "episodes"
q.save(q.OUT / "capacity-A.json", {"chosen": 48})
q.start_service = launch
label = model.name + q.CABINET_PROTOCOL
score = q.evaluate(label, model, "A", "formal")
print(score["success"], score["n"])
PY
```
