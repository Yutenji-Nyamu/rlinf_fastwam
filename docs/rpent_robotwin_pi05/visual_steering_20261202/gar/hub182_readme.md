# GAR 182 · 五任务 10 万步中测

[五题动作专家](https://www.modelscope.cn/models/yutenjiNyamu/SidneyXie-pi05_robotwin-backup/files?path=experts%2Fmultitask%2Fgar182-h160-100000) · [源码和实配](https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/gar182-five-h160-100k-20261227)

五题联合训练 20 万步的中点。每题从既有 192 局名单选取 48 个相同初景。三组各 240 局，原生 π₀.₅ 成功 166，GAR 自主 204，GAR 反应式 213。原生抽屉的 48 条从此前相同基线逐局提取。两组 GAR 均用同一份 100k 权重、160 步窗口、原速、一步生成。测量速度时额外运行的对照局独立保存，没有计入成绩。

## 按用途下载

- 五个按任务命名的 zip。每卷有 panel.json、scenes.json、三种模式各 48 个种子目录。native 为原生，autonomous 为自主，reactive 为启用预演和恢复的正式控制器。
- 每局 result.json 记录种子、指令、结果、动作步数和策略调用。GAR 的 tape.npz 包含逐步动作、状态、物体轨迹、原提案、模型输出、相机图像及标定。reaction.jsonl 记录反应式决策。原生的 rollout.npz 含执行动作、状态和动作提案，rgb.npz 保存相机画面。
- 每局 review.mp4 按每秒两幅回放已有的头、左腕、右腕图像。画面按决策时刻采集，时间间隔与真实执行不同。要检查连续运动，请用逐步动作复现。
- follow.zip 含 778 组目标响应测试的条件、逐组结果和 3,215 份输出。响应体现动作随目标改变的幅度。任务成功率单独由闭环给出。
- hub182_cases.csv 为 720 行逐局索引，runcheck182.json 含分任务汇总和性能对照。benchmark.json 列出分卷字节和 SHA-256。
- hub182_pool.json 列出全部训练来源。2,713 条轨迹有 599,683 个可训练起点，旧登记值 599,695 含 12 个已排除的兼容槽位。
- sampling.zip 保存训练目录索引、有效长度、20 万步抽样顺序和本次中点时已生成的分段映射。10 万步使用前 320 万次抽样。loss-through-100000.json 为每 500 次更新的平均训练损失。

模型加载时从对应底座恢复冻结部分，再加载动作专家。推理模型不含优化器。公开版本只包含复现所用数据和代码，双卡续训分片在项目服务器独立保护。
