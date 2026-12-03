# SFT 接入核查范围

- SZ1已完成CPU数据读取、GPU两次真实更新/存盘、namespace清理及CPU重载813项精确相等检查；[最终回执](../public/checkpoint-reload.json)。正式视觉标记＋完整文字的一次50k SFT已排队，尚未训练。
- 原FSDPVlaSftWorker只有data_loader直接为StatefulDataLoader时才单存数据迭代状态；本次官方OpenPI包装器不满足该分支。原checkpoint恢复模型、优化器、scheduler与RNG；数据迭代位置不构成逐batch精确恢复承诺。本轮未另写数据恢复机制。
- checkpoint完成标记基于原save.wait成功返回及两rank/full文件存在非空；CPU重新加载是独立验收，不在每次正式保存后重复完整读回大文件。
- 首次验收使用恢复的两局数据；正式配置使用100局数据。两步更新证明接线与数值更新，不代表任务成功率改善。
- checkpoint相对原始safetensors的差值包含原base初始化的BF16量化，不是两步训练更新量；更新直接证据是初始化后逐训练步前后probe。
- 精确重载使用修复factory：FP32训练checkpoint加载前后保留FP32，full_weights加载前分离实际已不同的embedding/lm_head保存键；813项检查没有放宽条件。A4训练产物使用该入口，普通推理的既有BF16合同保持。
