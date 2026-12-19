# 抽屉恢复提示 · 188/192 归档

后续的[新调度与防推续训 191/192](231_DRAWER_191.md)已另存。此页固定使用旧版 joint93。

[ModelScope 最佳组合](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/joint93-256-adamw-place36000-retry40000-prevent34500) · [校验回执](joint110-public.json) · [14 组评测](joint109-scorecard.json) · [全 36k 归档](214_DRAWER_JOINT_36K.md) · [逐局分析](215_DRAWER_CASES.md) · [训练三池](175_DRAWER_POOLS.md) · [用最高组合逐步复验](219_BEST_PREFIX.md)

**正式 A 组 188/192，97.9%。** 12 月 18 日 17 时 51 分，按计划完成单项 9 组、联合 3 组、补测 2 组。共 2,688 局，固定有效计算批量 16，全部重新从开局执行。各阶段专家的独立训练及评测另记，不影响这 14 组的排序。

|提示目录|训练步数|什么时候使用|
|---|---:|---|
|task|50,000|第一轮整任务专家，固定常驻槽 1|
|recenter|36,000|新版放置纠偏，遇到持物放偏或受阻时接手|
|regrasp|40,000|新版重抓，首抓失败后重新定位、夹稳抬高|
|prevent|34,500|新版防推落，在初始动作预演发现风险时提前接手|

三份恢复是各自新一轮训练的步号。槽 2 一次只用一份。只换同一份恢复权重，需同时保持其余权重、调度和评测口径不变。与 36/40/40 同比，仅调整防推落后救回 877。余下 70、819、892、964。21 个恢复示范来源以外的 171 局中成功 170 局，失败的是右手空拉的 892。

模型库版本 `bb1beb9858629d68cfe242533cf9d87269b1c221`。子目录四份推理提示及其配置，加上 size_slots.json、evaluation.json、README.md 共 11 个文件。逐一回读与本地 SHA-256 核对，原生加载器分别载入单任务及三种恢复组合，图文和动作向量全部逐值一致。保留前一版本，不含优化器或其他中间断点。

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

root = Path(tempfile.mkdtemp(prefix="drawer-joint188-", dir=Path.cwd()))
print(root, flush=True)
base = q.BASE.resolve(strict=True)
assert (base / "model.safetensors").is_file()
url = ("https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/"
       "resolve/bb1beb9858629d68cfe242533cf9d87269b1c221/prompts/put_object_cabinet/joint93-256-adamw-place36000-retry40000-prevent34500/")
model = root / "cabinet-joint93-mix108b-36000-40000-34500"
files = {
    "size_slots.json": "d00f231a54c30f2886ed3ca8ca05d128a318a8c936a41164e870a47cc39b81f7",
    "README.md": "3bf0b27c3a0b45027a335bb68716794499c148175a10ab4eb79b07de1683c507",
    "evaluation.json": "48c11db01f05bee681dcbdf98c4602ae8adcfe3384ea8057bb83acc3088f967d",
    "recenter/size_policy.json": "2bcc698509ec6ed5c0b55df141b78651c6479ded6c43f9333e395058b47e45fb",
    "recenter/size_prompt.pt": "1a92d5442398a25661e7afef2619dec91e721a32bf9f9374bdf60f062451270d",
    "prevent/size_policy.json": "e2919338da5dad707e868b2731a81e534ea70bfd6d6cc16d9016804fb5b5b122",
    "prevent/size_prompt.pt": "60986e65c1be1b984cd78d1fec8a7b719a84559b1bdcfbb2f11d9c2970be5ab8",
    "regrasp/size_policy.json": "6911b8f2daf821fef33a34531460a9f829e7d8b2f6dfc6275814ae9569c48c97",
    "regrasp/size_prompt.pt": "32c2e7347e2be35732655668a4c7dce751be86489653678b23508cefa1112494",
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
