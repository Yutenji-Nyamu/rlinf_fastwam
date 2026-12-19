# GAR 运行与轻量断点

[GAR 导航](README.md) · [训练和选点](47_train.md) · [快盘与迁移](51_storage.md) · [双卡对照及采用原因](../237_SPEED125.md)

## 当前配方

两段都用 50 条示教、13,460 个起点，每个窗口 50 步。自主从原 9,500 步续到 50k，通过三组完整评测选父权重。引导用新优化器再训 50k，三份候选各评五种引导密度。每 500 步存档。恢复软提示继续只存提示及训练状态。

|阶段|总批量/每卡|保留中间结果的层数|冻结图文特征|存档格式|
|---|---|---|---|---|
|自主|32/16|12|cache_full|gar-ae-125|
|引导|32/16|6|cache_full|gar-ae-125|

[正式启动](../../../../exports/visual-steering-1202/ops/gar_train117.py)的 build 读取旧配方，production 只改变两段正式训练。已在服务器验证配置生成和入口编译，独立短测仍保留原始配置。以每次启动的 resolved.yaml 为实际配置回执。[训练器](../../../../exports/visual-steering-1202/training/gar_worker117.py)在引导阶段严格加载父权重，并加入 14,336 个标记参数。

## 运行时看什么

- [图文缓存](../../../../exports/visual-steering-1202/training/gar_prefix125.py)只用于无软提示、图文分支冻结且未开启图像增强的 GAR。每个进程按帧、词元和掩码索引。任一卡有缺失，两卡都走原计算，分别只收录尚未见过的行。两卡均完整命中才跳过冻结层。
- 两份 prefix125-rank-*.json 记录条目数、主存字节数、累计及最近 100 步命中数。进程重启后从空库开始，断点不保存缓存。观察首次填充、首次全部命中、命中后的实际步速和数据等待。原始抽样顺序下，首次全批命中预计在自主 11.3k、引导 1.7k 附近。
- [存取入口](../../../../exports/visual-steering-1202/training/gar_checkpoint125.py)在 size_policy.json 中用 gar_format=gar-ae-125 标识。原 9,500 步完整断点保留。新档依赖对应的 Sidney 原始基座。
- actor/model_state_dict/full_weights.pt 沿用文件名，保存 209 份动作专家及接口张量、键顺序和冻结基座摘要。引导另存标记投影。每个训练进程首次写入核对从基座还原的 604 份冻结张量，再复用已核验的摘要。[精度与词嵌入处理](../236_GAR_AE124.md)。
- 两个 actor/local_shard_checkpoint/checkpoint_rank_*.pt 各保留本卡的优化器、学习率调度、随机状态和版本。两卡写完才发布 size_complete.json，沿用[文件轮换和保护](../../../../exports/visual-steering-1202/training/gar_storage118.py)。续训读对应分片并交给原 FSDP 加载器。
- [推理入口](../../../../exports/visual-steering-1202/training/size_prompts.py)识别旧完整权重与新格式。需要完整参数时使用 gar_checkpoint125.load_weights(path)，基座摘要不符时停止。

## 验证记录

|检查|结果|
|---|---|
|[真实 9.5k CPU 转换](../../../../exports/visual-steering-1202/ops/gar_checkpoint_test125.py)|813 份模型张量、两卡完整续训字典逐字节一致|
|引导格式|增加非零的 1,024 × 14 标记张量后 814 份回读一致。用于验证格式，未使用引导长训产生的权重|
|[真实双卡 FSDP](../../../../exports/visual-steering-1202/training/gar_resume124.py)|独立目录加载旧 9.5k，写出新档，分别从两种档更新两步。两卡输入、噪声、梯度、权重和损失相同。第 1、2 步 loss 为 0.00309657、0.00348862|
|空间|原档 51.47 GiB，新档 7.75 GiB，其中推理增量 2.58 GiB。两段余下 181 次存档按此估算少写约 7.73 TiB，快盘占用另按轮换计算|
|实测耗时|旧档加载 18.50 秒，新档 20.75 秒。新进程首次双卡保存 56.02 秒，原 9.5k 正式保存 57.87 秒，计时条件不同。前次 CPU 的 5.91 秒仅计写文件。后续以同进程第二次起的完整暂停计时判断是否异步化|
