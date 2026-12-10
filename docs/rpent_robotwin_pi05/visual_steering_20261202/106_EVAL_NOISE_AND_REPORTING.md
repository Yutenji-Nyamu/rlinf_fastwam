# π0.5 的训练噪声与固定评测

## 正式口径

同任务的所有权重共享一张 192 行的场景和指令表。尺寸排序已冻结。物品放柜按本任务官方 clean 压缩包的 50 个种子先验收，再从其最大种子 426 后逐一验收。只收专家执行规划和原生终局都通过、且能匹配官方训练原句的场景。训练种子 0 在柜子预检复现中抽到的魔方变体与原示教不同，因而以实际预筛场景的物体、手臂与重置核验为准。每个任务分别保存训练种子命中组和顺延组。本轮暂停增加动作噪声重复组。

基座每个任务评一份权重、一次 192 局。每项训练评终点、末 500 步平均 loss 最低的其余存档、与终点靠近的另一个存档，各 192 局。展示全部三个分数，并报告最高分及对应步数；并列保留各步数。基座第一轮尺寸排序 132/192（68.75%），训练种子 31/48，顺延种子 101/144。[队列](104_TRAIN_ORIGIN_AND_QUEUE.md) · [真实请求审计](../../../exports/visual-steering-1202/public/size-noise-timing-dec10.json)

## 固定什么

RoboTwin 官方评测按种子建场，让专家预筛，再将通过的场景重置给策略。任务环境在开局设置 NumPy 和 Torch 的全局种子。每次调用策略时如何给动作模型分配噪声，由策略实现决定。OpenPI 的 JAX 推理入口每次拆出新随机键；其 PyTorch 动作采样器在未指定噪声时抽标准高斯，也允许显式给定噪声。[官方评测](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/script/eval_policy.py#L144-L240) · [环境重置](https://github.com/RoboTwin-Platform/RoboTwin/blob/c3ddfa8b97d5519efa828b075999bd0006778e5e/envs/_base_task.py#L53-L57) · [OpenPI 推理入口](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/policy.py)

12 月 4 日我们把并发采集请求合批时，引入按任务、场景和调用序号分别派发噪声。同一场景的请求先到或后到、跟哪几局拼成一批，都能拿到自己的抽样。12 月 7 日接入尺寸排序正式评测。第 1 次调用的键如 `blocks_ranking_size:0:1`。SHA-256 摘要的前 8 字节按大端读成整数，再对 `2^63-1` 取余；推理服务用该数设置独立 CUDA 随机生成器，抽取 50×32 个标准高斯值，作整块动作去噪的起点。单卡一次处理整批时分别生成各请求的噪声。种子 0 的前两次整数分别是 54317535104846527、7354480913582357804。本轮基座 2,833 次实际调用逐条吻合。[12 月 4 日提交](https://github.com/Yutenji-Nyamu/rlinf_fastwam/commit/7560d870b) · [12 月 7 日提交](https://github.com/Yutenji-Nyamu/rlinf_fastwam/commit/2b2eecacd) · [推理服务](../../../exports/visual-steering-1202/inference/batched_pi05.py)

训练时每个动作窗口抽高斯噪声和流匹配时间。相同示教窗口下次出现可以得到不同噪声和时间，训练去预测从示教动作到噪声的差。推理从标准高斯出发，按 10 次积分生成最多 50 个动作再取新观测。两边的噪声分布一致，训练覆盖许多抽样；评测让各权重共享每个场景每次调用的抽样。完全固定噪声后，浮点批处理和仿真复跑仍可能有微小差异。[训练数据流](../../../exports/visual-steering-1202/training/upstream/rlinf/models/embodiment/openpi/openpi_action_model.py) · [OpenPI 动作采样](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/pi0_pytorch.py)

固定场景进行配对对比有实践先例。Diffusion Policy 的 Push-T 测试按起始编号固定各评测环境，其扩散策略仍从高斯张量出发。模拟实验使用共同随机数来减小策略之间差值的波动。若后续要研究同一模型对动作噪声的敏感性，可以在同一 192 场景换多套噪声，同时给所有待比较的模型相同的各套噪声，按场景配对汇总。本轮只使用原来的一套。[Push-T 评测器](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/env_runner/pusht_image_runner.py) · [策略采样](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/policy/diffusion_unet_image_policy.py) · [共同随机数](https://doi.org/10.1287/mnsc.38.6.884)
