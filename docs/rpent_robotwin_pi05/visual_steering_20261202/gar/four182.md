# GAR 182 · 四个新增任务的完整派生轨迹

本分卷集只收录重新构造并逐步采集的示范。派生轨迹覆盖积木交接、罐子入篮提起、双罐入盒、双手扫码。抽屉数据另行归档，原始 RoboTwin 专家按各自来源取得。文件内的结局表示教师示范通过官方成功条件，继续静置 200 个物理小步后仍成功。

## 从一条轨迹取训练窗口

安装 NumPy 和 zstandard。将 `readfour182.py` 放在分卷旁。运行 `python readfour182.py scanner-00.zip` 即可核对卷内每条轨迹的开头、中间和最后一个有效起点。训练窗口默认 160 控制步，可自行改长度。

```python
import zipfile
from readfour182 import episodes, read_episode, window

with zipfile.ZipFile("scanner-00.zip") as f:
    name = episodes(f)[0]
    meta, state, image = read_episode(f, name)
    row = window(meta, state, image, t=meta["cut"], length=160)
    print(row["text"], row["rgb"].shape, row["valid"].sum())
```

|卷内文件|含义|
|---|---|
|metadata.json|任务、种子、场景、指令、类别、语义事件、动作长度和各文件摘要。更改了顺序指令时保留原句。|
|rgb.zst、offsets.npy、views.npy|按步独立压缩、偏移量和每步摘要。每步头部、左腕、右腕，RGB，3 × 240 × 320 × 3，uint8。|
|q.npy|N+1 个双臂关节和夹爪指令状态。前六维左臂，第七维左爪，右侧同理。|
|execution.npz|act 是 N 个实际回放指令。q 为对应状态，robot 是双臂实测关节和末端位姿，w 为任务物体位置，after 为静置后物体位置，intrinsic 与 extrinsic 为相机参数。|

第 t 组图像对应执行动作前的 q[t]。第一个训练目标为 q[t+1]。从 cut 到 stop 之间选起点，含左端，不含右端。恢复示范可以查看接管前的所有动作和图像，训练从接管位置开始。最后不足一个窗口的部分用末态填充，valid 为假，既不计算损失也不给引导。

同景分支保留各自的完整动作、语义事件和目标。选择窗口后再决定引导点和风格文字。先后顺序改变而原指令包含顺序要求时，使用不指定先后的共同指令。连续三机位画面可重新制成对照视频，不需要重跑仿真。

complete182.json 给出各卷的文件名、字节数、SHA-256、轨迹编号、步数和有效起点。每个分卷可独立读取。

## 项目入口

[构造与物理核验](episodes182.md) · [真实失败的处理](real182.md) · [分卷导出](fourkit182.py) · [独立读取](readfour182.py) · [逐帧复核](assets182.py) · [合池](pool182.py)

试打包的两条扫码轨迹共 264 个控制步，独立读取器解压的 792 张三机位画面和 264 份训练目标全部与服务器原件一致。另外 1,907 条逐步采集后按[完整性检查](seal182.py)逐条复核。
