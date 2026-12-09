# 尺寸排序三池快照 · 261209

本次只归档此前已完成的样本。正式队列继续训练和裸评，新增采集、失败恢复、补标及入池须在前一阶段评测完成后进行。

| 视图 | 已有轨迹 | 已打包的内容 | 总帧 / 可作正监督动作 |
|---|---:|---|---:|
| 原图 | 51 | 50 条官方 clean，加 1 条已完成双视图的自然成功。这个快照登记原图池数量 | 见已有原图包 |
| 标记 | 62 | 50 条官方 clean、11 条早期已标策略成功、1 条后续已完成双视图的自然成功 | 29,039 / 28,963 |
| 成功恢复 | 19 | 2 条早期成功恢复、17 条已有原生仿真成功记录的评测恢复 | 7,924 / 6,715 |

每个视图保留原有可监督区间、逐帧标签、带标记头图、双腕原图、14 维状态和动作。早期两条恢复包含完整前缀及纠正。后续 17 条的逐动作图从教师介入时起，压缩包另带此前真实留存的策略输入。恢复包中的等待、落空等帧只有落在原审核区间时才进入正监督。三个数是视图数，同一成功轨迹可同时进入原图和标记池。

本次公开 81 个独立 ZIP 和索引、校验清单、许可证、离线读取器等共 87 个项目文件，8,911,212,861 字节。整理只读取已有成品，不运行仿真和标注模型。打包时从五种来源组合各读出一条，核对三相机、动作和标签。[魔搭 261209 快照](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Blocks-Ranking-Size-Pools-261209) · [离线读取器](../../../exports/visual-steering-1202/data/read_size_pool_snapshot.py) · [打包程序](../../../exports/visual-steering-1202/ops/publish_size_pool_snapshot.py)

此前已公开 50 条官方原图和标记图及 150 个分段。早期多任务恢复库已含本任务种子 100057、100062。本次把两个时期的成品按当前训练视图放进同一个带日期的快照。[原官方分段包](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-Blocks-Ranking-Size-Subtasks) · [早期多任务恢复库](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Recoveries)
