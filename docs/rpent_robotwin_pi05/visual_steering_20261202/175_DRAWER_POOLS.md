# 抽屉三池归档与固定批量对照 · 261216

[项目索引](00_INDEX.md) · [数据仓库](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Put-Object-Cabinet-Regrasp-261214/files?path=iterations/261216) · [逐条验收与校验值](cabinet-76.json) · [前期方案](173_DRAWER_ITERATION.md) · [仿真与预演](176_SIM_CPU_AND_WARM.md)

## 本次数据

三路独立取样。每路池 1 引用同一份 50 条原始示教，共 13,460 步。池 2 是示教内的关键动作区间。池 3 是完整恢复轨迹，只有教师接手后的指定区间参与损失。抽样按 1∶2∶3，三个连续 B32 更新共取 16、32、48 个窗口。恢复池先等概率选轨迹，再选有效起点。未满 50 个动作时只对有效部分求平均。

|版本|池 2 有效起点|池 3 保留＋新增|池 3 全程步数|池 3 有效动作|训练起点|新增步数|
|---|---:|---:|---:|---:|---|---:|
|[放置纠偏](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Put-Object-Cabinet-Regrasp-261214/files?path=iterations/261216/placement75)|3,279|4＋7|3,425|421|回中 44.5k|25,000|
|[重抓迭代](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Put-Object-Cabinet-Regrasp-261214/files?path=iterations/261216/retry75)|3,125|8＋4|4,326|1,893|重抓 46.5k|25,000|
|[防推落](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Put-Object-Cabinet-Regrasp-261214/files?path=iterations/261216/prevent75)|3,125|0＋6|1,834|1,250|槽 1 50k|30,000|

[脚本](../../../exports/visual-steering-1202/ops/publish_cabinet_pools76.py) 在原 ModelScope 数据仓库新增 `iterations/261216/`，保留旧版。三个版本共 1,969,091,124 字节。已逐个验证云端 50 份共享示教和 29 份恢复 Parquet 的 SHA-256，回读 59 个元数据、索引、脚本与说明文件逐字节匹配。没有权重。下载根目录的 `raw/` 和目标子目录，保留相对位置。在数据仓库根目录执行下例，另两路只替换目录名。

```sh
python iterations/261216/placement75/read_pools.py
```

该命令按本机位置生成 `windows.json`。每路独立使用。分发前已经在临时目录重建文件结构，试读三份目录并核对区间。下载后如需验证内容，在根目录执行 `sha256sum -c iterations/261216/placement75/shared-raw.sha256`，再进入该子目录执行 `sha256sum -c SHA256SUMS`。

## 新增示范逐条核验

[验收程序](../../../exports/visual-steering-1202/ops/cabinet_pool_review76.py) 从训练文件反读，逐步与仿真采集核对 9,585 步状态与动作、28,755 张三相机图，全部一致。核对三路各 50 条专家与关键区间、起始、第 500 步和末段的抽样数量和 50 步截断。恢复动作哈希共 29 个，互不重复。新增 17 条逐条看接管、中段、监督末步和终局前图。表内区间左闭右开，终局步数含完整前段。

|方向|种子|物体|监督区间|有效动作|终局步数|
|---|---:|---|---|---:|---:|
|放置纠偏|563|048_stapler/base1|[243, 286)|43|286|
|放置纠偏|1008|075_bread/base1|[347, 390)|43|390|
|放置纠偏|1176|081_playingcards/base2|[343, 395)|52|395|
|放置纠偏|1842|107_soap/base0|[202, 258)|56|258|
|放置纠偏|223|107_soap/base0|[250, 254)|4|254|
|放置纠偏|1097|048_stapler/base2|[250, 258)|8|258|
|放置纠偏|1954|107_soap/base0|[240, 254)|14|254|
|重抓|70|077_phone/base3|[100, 279)|179|345|
|重抓|940|047_mouse/base1|[250, 342)|92|411|
|重抓|658|047_mouse/base1|[250, 357)|107|425|
|重抓|1242|081_playingcards/base2|[250, 359)|109|411|
|防推落|281|073_rubikscube/base1|[35, 239)|204|302|
|防推落|819|077_phone/base3|[51, 262)|211|316|
|防推落|877|073_rubikscube/base0|[35, 240)|205|295|
|防推落|61|081_playingcards/base1|[37, 237)|200|289|
|防推落|70|077_phone/base3|[43, 274)|231|336|
|防推落|1008|075_bread/base1|[36, 235)|199|296|

- 放置用搬运、对准、松爪作关键段，示范保留原碰撞。563、1008 先退出柜沿。223、1097 分别只修正最后 4、8 步。
- 重抓和防推落用接近、抓取、抬升作关键段。池 3 监督到实际抬起 12 cm，完整轨迹继续到官方成功。重抓 964 的新接管点为第 100 步，五条尝试均未通过，仅保留原池里第 50 步接手的成功版本。70 的预防在第 43 步提前撤手、回位后重抓，第 336 步成功。其第 100 步重抓来自另一条独立记录。
- 采集中复用相同配置的并行候选。每个尝试独立落盘，核对配置、种子、前缀和原生成功后再接入原有录制流程。[预采](../../../exports/visual-steering-1202/ops/cabinet_prefetch76.py) · [教师](../../../exports/visual-steering-1202/ops/cabinet_teacher75.py) · [抽样](../../../exports/visual-steering-1202/training/size_pools.py) · [损失](../../../exports/visual-steering-1202/training/size_worker.py) · [实图页生成](../../../exports/visual-steering-1202/ops/cabinet_view76.py)

## 权重、预算和比较方法

前两路从训练过的提示继续，新建 AdamW。旧回中和重抓的末 500 步平均损失从 20k 到 30k 分别下降 19% 和 15%，30k 到 50k 分别只再降约 6%。固定批量的后期成绩也基本持平。将已有能力各追加 25k，新练的防推落从槽 1 复制初值给 30k。每步双卡合计批量 32，每路约有 40 万、40 万、48 万次恢复窗口抽样。步数是本轮预算。三路都冻结槽 1，保持加速配置，余弦 0.01→0.001，各评三份不同存档，取终点、其余中末 500 步平均训练损失最低、再从剩余选约 90% 处。

服务器保留槽 1、重抓、回中分别 500、100、100 份带完成标记和提示权重的保存点。已在 [ModelScope 权重仓库](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=prompts/put_object_cabinet) 验证槽 1 50k、重抓 27k 和 46.5k。回中 44.5k 已另行[归档并回读验证](177_DRAWER_STABILITY.md)。详见[哈希](cabinet-75.json)。

固定对照 12 月 16 日 12:32 至 17:42 完成 15 组，共 2,880 局。仿真每卡 48 路。[普通抽屉评测](../../../exports/visual-steering-1202/ops/size_runtime.py) 默认固定计算宽度 16，按同一路提示合批，缺的复制最后一条输入和相应噪声，丢弃补齐输出。普通入口设置 `CABINET_BATCH_MODE=dynamic` 可复现原动态合批。对照队列显式固定宽度，保留同一场景、指令、动作噪声和原生相机。[PyTorch 数值说明](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) 解释了批量形状变化可能带来的舍入差异。

|固定 16 的组合|权重步数|每组成功 / 192|
|---|---|---:|
|槽 1|50k|172|
|槽 1 ＋重抓|27、31、35、39、45、46.5、50k|均为 175，成败逐局一致|
|重抓 46.5k ＋偏放时仅重新规划|无新增权重|177|
|重抓 46.5k ＋回中|30、35.5、39、44.5、45、50k|均为 178，有一局救回对象不同|

旧动态批量的 184/192 与固定 16 分栏看。先用旧回中 44.5k 评新调度，再依次训练和评估三路，均逐一替换变量。保留旧放置训练 29k 续训队列。[逐组结果](sim-76.json) · [队列](../../../exports/visual-steering-1202/ops/cabinet_iteration75.py)
