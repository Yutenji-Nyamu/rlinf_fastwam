# GAR 186 · 抽屉的成功教师怎样给 Ora 提供关键目标

[186 总纲](plan186.md) · [三种上层模型](rua186.md) · [114 原记录](38_bound.md) · [逐局明细](guide114.json)

**确有一套全过的固定函数。** 把 GAR 114 的 `clear_end` 组与本轮 [X-VLA 抽屉 48 景](x185/native48.json)按种子逐一配对，首次成功为 48/48，静置后仍通过 47/48。以下是历史记录重算，X-VLA 实测另记。

## 一个比爪宽更有区分度的测试

设物品已夹稳，抽屉已打开。请上层判断左臂能否越过柜沿。114 对同批初景改动放置及遇阻后的插值目标，其他规则相同。[控制逻辑](carry114.py) · [官方判分与额外静置](chain109.py)

| 放置计划 | 192 景首次 / 静置 | 48 景首次 / 静置 |
|---|---:|---:|
| 只给落点 | 127 / 127 | 35 / 35 |
| 抽屉上方、落点 | 181 / 175 | 45 / 43 |
| 柜沿前留出净空、落点 | **192 / 190** | **48 / 47** |

例如 **1873 号**，只给落点或先到抽屉上方都没有触发松爪。改为先留净空，第 262 步成功，静置 200 个物理小步后仍通过。两种双点方案的中间位置和到达时刻一起变了。**1891 号** 是 48 景里唯一需要绕行再卸力的现场，首次通过，静置后偏离。整组另一例是 1041 号。

## 点是在什么时候给的

- 前段用开局 RGB、标定、机器人状态和示教参数。左手 3 点为物品上方、抓位、抬起，右手 3 点为把手前、对准、拉开。用关节三次插值完成，夹爪另有时序。
- 第 227 步后才读取物品与抽屉位置、持物接触和受阻等仿真反馈。按当时的状态规划左臂 **+10 步越沿、+36 步放置**，用关节分段线性插值。是否提前张爪、绕行或卸力由后续反馈决定。[实际决策时间](42_alignment.md)
- 187 局发出 8 个手臂目标，1 局 9 个，3 局 10 个，1 局 11 个。另有左爪闭、右爪闭、左爪开，按两条闭合曲线起止及松手记作 5 个夹爪标记。**放置开始后**的 390 次新决策中，196 次给两个姿态，194 次给一个目标（含松爪和卸力）。不能把全局 8 个姿态连同未来反馈一次交给模型。
- 114 的 0 号原定 263 步到放置位，实际 261 步读到可放信号，262 步改发开爪。对于 Ora 的监督，需区分当时计划的落点与后来实际执行的新动作。旧 JSON 只有事件时刻和执行结果，精确关节值要从对应状态调用教师生成并记录。

## 建议给 Ora 的最小训练任务

1. 从 **X-GAR 真正到达的状态** 开始。取仍夹持、已开柜、将越沿的三机位图、手臂状态和 160 步草稿，保留原始噪声。旧版 +10、+36 是插值器的相对时间参考，X 的起点和速度要按该次草稿及复演重新确定。
2. 教师从同一状态分别试不改、只给落点、给越沿和落点。若原案已稳定成功，标接受。失败且有稳定替代时，标最少的有效目标。三者都失败则留给恢复教师处理。不要从未来执行结果反填当前可观察的信息。早期 GAR 44k 给满四点档上限，曾救回 3 局同时改坏 13 局，[同景结果](64_matrix.md)支持保留接受选项。
3. 每个目标包含相对步号、手、手臂或夹爪、目标值。沿用 [X-GAR 的稀疏入口](x185/infer185.py)，每个手臂目标写六关节，再用正运动学转为九维末端表示。夹爪开度独立给点。Ora 可先输出接受或一至两个有时间的目标，保留可选简短进度描述。夹爪松开需新观察后再判断。
4. [182 抽屉的 128 万个抽样窗口](coverage182.json)平均 3.419 点。有点的窗口中 46.50% 给 1–2 个，78.54% 给 1–5 个。[X 的取点器](x185/xdata.py)沿用[同一套数量规则](guide182.py)，上限 20，按窗口内事件与分叉选点。这里的一至两点符合已有稀疏输入。先核同景下的命中、救回、误改和时间，再决定是否扩展为更多点。

## 复算

在本目录用 Python 运行以下片段。读取的是既有数据，未调用仿真或训练。

```python
import json
from collections import Counter
from pathlib import Path
from count114 import count

def load(name):
    return json.loads(Path(name).read_bytes())

runs = load("guide114.json")
drawer, = [t for t in load("x185/native48.json")["tasks"]
           if t["task"] == "put_object_cabinet"]
panel = {r[0] for r in drawer["cases"]}
all_seeds = {r["seed"] for r in runs["clear_end"]}
assert len(panel) == 48 and len(all_seeds) == 192 and panel < all_seeds

for name in ("end", "above_end", "clear_end"):
    group = runs[name]
    assert len(group) == 192 and {r["seed"] for r in group} == all_seeds
    for seeds in (all_seeds, panel):
        rows = [r for r in group if r["seed"] in seeds]
        print(name, len(rows), sum(r["ok"] for r in rows),
              sum(r["ok"] and r.get("inside", False) for r in rows))
        if name == "clear_end":
            print(Counter(count(r)[0] for r in rows),
                  [r["seed"] for r in rows if not r["inside"]])
            print(Counter(len(offsets) for r in rows for _, _, offsets in r["events"]))
        elif seeds == panel:
            print([r["seed"] for r in rows if not r["ok"]])

stats, = [r for r in load("coverage182.json")["sampling"]["by_task"]
          if r["name"] == drawer["task"]]
k = stats["by_k"]
print(sum(k), sum(i*n for i,n in enumerate(k))/sum(k),
      sum(k[1:3])/sum(k[1:]), sum(k[1:6])/sum(k[1:]))
```
