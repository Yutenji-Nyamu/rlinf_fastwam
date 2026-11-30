# Dojo GRPO 的 64 路仿真、32 路模型推理

每卡同时运行 64 个环境。在一次动作查询中，模型按环境顺序先处理 0–31，再处理 32–63；每半保留四个完整的八局布局组。每半都调用原来的 `predict_action_batch(mode="train")`，把动作和采样时实际返回的旧策略概率、去噪步、动作链和观测移到 CPU，再按同一顺序拼回。第一半的结果在第二次 GPU 前向前已移出显存。学习器仍从同一整轮的 256 局计算优势和更新。

在实验专属源码运行 `python split_policy.py <source>/rlinf/workers/rollout/hf/huggingface_worker.py`，并在 64 路训练配置使用 `rollout.dojo_train_inference_microbatch: 32`。评估以及没有设置该字段的对照训练保留原生推理。模块只作用于本次私有 HF worker 的模型调用。删去该配置字段并重新启动 Worker 即可回退至默认行为。

CPU 配对测试使用部署环境的 RLinf 拼接函数：`PYTHONPATH=<source> python test_split_policy.py <source>/rlinf/workers/rollout/hf/huggingface_worker.py`。同一随机状态下与显式连续调用两次原生 32 路逐字段比较。两半连续消费随机数；多八局环境组成一次仿真批后，布局和随机采样调度可能与原来四批方案不同。真实训练验收以原生 700 步采样、更新、检查点和独评为准。
