# 回看 892 和其余 191 局

[里程碑](README.md) · [ModelScope 评测包](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet/joint113-256-adamw-place36000-retry40000-prevent22500-reopen27000/evidence) · [逐局索引](episodes.json) · [生成脚本](../../../../exports/visual-steering-1202/ops/drawer_evidence128.py)

## 最快看懂的方法

先看 `892.mp4`。左边是头相机，另两格是左、右腕。第 135 步，左手拿稳玩具车，右手向后拉了，抽屉只开了 1.514 mm。看画面上方的 `REOPEN + TASK`。第 319 步开度达到 14.56 cm，提示交回 `TASK`，第 397 步达到成功条件。和 191 局版本相比，前 135 步逐步记录相同。

|文件|内容|
|---|---|
|`892.mp4`|9 秒，右手重开全程的 9 次输入|
|`recoveries.mp4`|153 秒，20 个触发恢复的场景|
|`all.mp4`|18 分 28 秒，192 个场景共 1,108 次观察|
|`formal-A-192.zip`|逐局原始数组、指令、实际执行区间、初末帧、判分和提示切换|
|`episodes.json`|种子、执行步数、调用数、触发的提示和进入、退出时间|

本次正式评测采用 `policy-inputs` 录制，每次策略观察展示一秒，各次之间的物理步数不同。原始素材没有连续逐帧录像。要核对精确像素或控制值请读压缩包。

**本地交互。** 下载 [review.html](review.html) 和 `all.mp4` 放同一目录，将后者命名为 `drawer192-all.mp4`。双击网页，或在该目录执行 `python -m http.server 9137 --bind 127.0.0.1` 后访问 `http://127.0.0.1:9137/review.html`。70 看撤臂后的再观察，1176 看重抓后如何切到放置纠偏，0 看普通操作。

## 取出一次推理的原始记录

在下载的 `evidence` 目录运行。只依赖 NumPy。

```python
import io, json, zipfile
import numpy as np

with zipfile.ZipFile("formal-A-192.zip") as z:
    root = "seed-892/"
    events = json.loads(z.read(root + "slot-events.json"))
    chunks = list(map(json.loads, z.read(root + "chunks.jsonl").splitlines()))
    for c in chunks:
        t = c["start"]
        with np.load(io.BytesIO(z.read(root + f"input-{t:04d}.npz")), allow_pickle=False) as x:
            print(t, c["end"], c["route"], c["noise_seed"], x["actions"].shape)
    with np.load(io.BytesIO(z.read(root + "scorer.npz")), allow_pickle=False) as s:
        assert s["step_xyz_tcp_grip_qpos"].shape == (397, 29)
```

`head` 和 `wrists` 是原图，`model_head` 是模型侧头图，`state` 有 14 维。`actions` 保存 50 × 14 的动作块。只取 `end-start` 步作为本次执行部分。部分场景另有 `veto-*.npy` 和 `pre-retreat-*.npy`，分别保留被拒绝的计划、固定撤臂前的输出。逐步情况以 `scorer.npz`、提示切换以 `slot-events.json` 为准。
