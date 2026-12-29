# 185 终评讨论 · 每题 48 局会改变选出的权重吗？

## 12 月 29 日已接入首轮 48 局

[运行入口](../finalpanel185.py) 挂在五任务训练完成回执之后。旧入口只设置了保留权重，缺少自动终评。补接程序只等待 125k，之后通过 X-VLA 现有的存档让卡接口取得原前台锁。训练未完成时不请求让卡。终评结束恢复原 X-VLA 续训与评测，保留原缓存和其他排期。

- 先做三份权重每题同样的 48 局原速反应式，合计 720 局。按总成功数选首轮优胜者。并列时保留所有并列结果，以较晚的一份跑风格。
- 选中权重在同一批 240 个初景做自主原速、反应式快速、小心和高抬，合计 960 局。每个任务相同初景连续评测，任务间串行。复用 182 三模型 16 路、单模型 24 路，已有计算一致性、动态分工和显示复用逻辑均沿用。
- 三份权重共同做 9,645 次 follow 生成，CPU 并行。没有恢复十万步中测。通过 182 的 720 份真实逐局记录复核得分和排序。两种工作量均做了 CPU 分发检查。另用 185 第 7,500 步真实权重通过 CPU follow 接口测试，3 组、18 次生成。首轮闭环等待训练结束。
- 自动执行的是 1,680 局。若再做正式选优，在相同租约内调用 `evaluate(192)`，读取原 48 局回执，只补三个候选每题剩余 144 局。如果优胜权重变了，给新优胜者单独做 960 局同景对照。下表 3,840 是单次方案的有效结果数，换优胜者需另计先前做完的 960 局。
- 运行记录在 pi185/panel-state.json 和 pi185/final。状态 waiting_125000 表示等待训练结束，done48.json 写出才代表首轮闭环和 follow 完成。

2026-12-29。复算 182 的真实闭环记录，185 尚未生成终评成绩。建议每题 48 局看趋势，正式选权重按同一题库补足 192 局。这里只讨论 π₀.₅ 的终评，保留已取消中测的决定和 X-VLA 既有排期。

## 同一批权重，排序反转

182 的 [100k 中测](../half182.md)每题 48 局，[正式终评](../archive185/winner.md)每题 192 局。用中测前锁定的 [48 个初景](../halfseeds182.json)筛出终评逐局记录。只比较原速反应式、CFG 1、一步去噪、160 步窗口，三份权重逐题逐种子配对。

|每份权重的初景|177.5k|180k|200k|
|---|---:|---:|---:|
|抽屉 48|46|44|44|
|交接 48|36|40|40|
|提篮 48|41|43|44|
|双罐 48|47|48|48|
|扫码 48|45|43|45|
|固定 240 局|215|218|**221**|
|余下 720 局|644|**649**|642|
|全部 960 局|859|**867**|863|

200k 在首批多赢 3 局，180k 在余下样本多赢 7 局。另按原分层配额重复无放回抽样 20,000 次，每次三权重使用完全相同的 240 个初景。180k 单独领先 8,895 次（44.5%），并列领先 2,477 次，未排第一 8,628 次。这描述 182 固定题库内选权重的稳定性。

## 185 可选规模

|用途|三权重原速反应式|优胜者自主原速及另外三种反应式风格|合计闭环|
|---|---:|---:|---:|
|快速比较|3 × 5 × 48|4 × 5 × 48|1,680|
|建议的正式选优|3 × 5 × 192|4 × 5 × 48|3,840|
|全部做满|3 × 5 × 192|4 × 5 × 192|6,720|

建议先跑固定 48，正式选优时三个候选各题只补剩余 144。优胜者的自主及风格比较使用同一份 48 场名单，对照原速也只取对应 48 行。比全量少 42.9% 闭环。三权重 follow 均保留每份 778 组、3,215 次生成，合计 9,645 次，独立于初景数量。

## 如何复用协议

- [选样程序](../halfselect182.py)先按原专家、后补入池、未入池分层，再按固定哈希排序选取。复算得到的列表与预存名单逐项一致。沿用[中测的显式名单](../half182.py)和原题库哈希、语言、限步、噪声协议。[评测器](../eval182.py)直接传 `size=48` 取的是题库前 48 个，需显式指定分层名单。保留同景复用和已验证的并发配置。
- [185 新增 86 条恢复](../archive185/delta185-sealed.json)与固定 240 局重合 21 个初景，其中 13 个原本未入池。按任务和种子重新标记后，未入池共 162 个，依题为 27、30、35、36、34。全量 960 局中未入池 634 个。可另报分组，沿用相同初景对照；恢复数据按 182 的失败选择，跨版本比较仍应同时展示总成绩。

## 复算入口

在 GAR 项目目录，使用[已发布逐局表 cases.csv](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar182-final/cases.csv)及[发布回执](../archive185/published-final.json)。本次按原表导出的各题各权重失败种子复算；全量计数和 180k 的 93 个失败初景分别与[终评摘要](../archive185/final-choice.json)、[恢复记录](../recovery185/evidence.json)交叉核对。以下代码直接读原表，NumPy 2.3.5。

```python
import csv, json
from pathlib import Path
import numpy as np

read = lambda name: json.loads(Path(name).read_bytes())
panel, groups = read('halfseeds182.json'), read('splits182.json')
weights = ('177500', '180000', '200000')
with open('cases.csv', encoding='utf-8-sig') as f:
    rows = [r for r in csv.DictReader(f) if r['style'] == 'normal']
score = {(r['task'], int(r['seed']), r['ckpt']): int(r['success']) for r in rows}
assert len(score) == len(rows) == 2880
rng = np.random.Generator(np.random.PCG64(185))
draws = np.zeros((20000, 3), dtype=np.int16)
for h, s in zip(panel, groups, strict=True):
    assert h['task'] == s['task']
    y = lambda seeds: np.asarray([[score[h['task'], i, k] for k in weights] for i in seeds])
    print(h['task'], y(h['seeds']).sum(0))
    for mark, n in h['counts'].items():
        seeds = sorted(r['seed'] for r in s['items'] if r['mark'] == mark)
        key = rng.random((len(draws), len(seeds)))
        ids = np.argpartition(key, n-1, axis=1)[:, :n]
        draws += y(seeds)[ids].sum(1)
top = draws == draws.max(axis=1, keepdims=True)
print('180k sole first', (top[:, 1] & (top.sum(1) == 1)).sum())
```
