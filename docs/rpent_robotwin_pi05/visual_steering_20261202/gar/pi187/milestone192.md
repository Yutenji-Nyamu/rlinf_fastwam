# π187 · 100k 里程碑

[五题实测与历史比较](mid100-191.md) · [模型仓](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fmultitask%2Fgar187-h160-100000) · [数据仓](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/files?path=evaluation%2Fgar187-100k) · [逐文件大小与 SHA-256](milestone192.json)

2027-01-01 冻结本轮第 100,000 次更新。同一组五题各 48 景，按抽屉、交接、提篮、双罐、扫码排序。

|控制|抽屉|交接|提篮|双罐|扫码|总计|
|---|---:|---:|---:|---:|---:|---:|
|纯 GAR|41|37|31|43|37|189|
|函数＋GAR|44|38|35|45|38|200|
|Astra＋GAR|44|40|31|45|37|197|

同画面 3 次，整局 10 次，官方成功即停。三组 720 局，另有三种风格共 144 局。48 对 follow 生成 188 份动作，29 对达到目标响应要求。整局 12 次和本轮任务提示调整另建记录。

## 怎样复现

1. 下载原模型仓根目录的 model.safetensors 和[动作专家](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/resolve/master/experts/multitask/gar187-h160-100000/actor/model_state_dict/full_weights.pt)，按同目录 size_policy.json 映射本机路径。沿用 Sidney e49e2ab、14 维关节控制、160 步一步生成。模型目录另有配方、逐景结果和说明。
2. 依次恢复[182 基础索引](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar182-100k/hub182_pool.json)、[185 增量](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/185-recovery/delta185.json)、[186 增量](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/186-recovery/delta186.json)、[187 增量](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/gar/187-recovery/delta187.json)。2,713 + 86 + 124 + 58 共 2,981 条。注册的 651,046 个起点去掉历史停用的 12 个抽屉槽，剩 651,034 个。188 候选池独立。
3. 对照 [runtime.zip](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar187-100k/runtime.zip) 内当时的 60 个源码文件和 [sampling.zip](https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin-GAR-Drawer-108-261221/resolve/master/evaluation/gar187-100k/sampling.zip) 内的索引、事件、采样表、每 500 步损失记录及评测。按原 125k 日程，总 batch 64，截取前 640 万次抽样。模型评测固定在 100k。源码快照保留原项目依赖，移植时重设路径。
4. 五个 physics 包按任务序号 0–4 存放动作、物理轨迹和观测。协作包括 1,172 次有效审阅的四张输入图、草稿、实际执行和去个人信息的决策字段。对照时关联任务与初景，同一份权重和首段噪声。后续开发试验不回填。

## 归档验收

模型仓 5 件共 2,773,912,081 字节。数据仓 9 件共 1,088,474,701 字节。全部匿名下载后逐件比较字节和 SHA-256。四个历史训练组件复用原仓并复验索引。服务器训练盘和独立盘各保留一份推理权重。100k 的优化器分片已按轮换策略释放，后续续训使用在跑作业的完整断点。

[模型归档入口](model192.py) · [数据及源码归档入口](assets192.py)
