# Agent visual steering · 2026-12-02

用已有 RPent＋RoboTwin＋Sidney π0.5，先把 agent 给出的抓取/放置点与子指令真正送入 VLA，再用相同示教构造语言/视觉两份数据做 SFT。

[唯一实现总览](../../docs/rpent_robotwin_pi05/visual_steering_20261202/04_BASELINE_AND_ENGINEERING_TREE.md)集中说明工程树、来源与取舍；本页记录执行入口和运行回执。

## 执行顺序

执行顺序：**在线短测 → 当前Dojo GRPO到300轮 → 语言SFT 50k → 视觉SFT 50k → 原FastWAM EXPO → RLT**。短测、数据、两步更新与精确重载已通过，GRPO已接回，正式SFT队列已启用并等待GRPO完成。

1. RPent 接线已通过 CPU 检查：新增 `pi05_act(instruction=..., guidance=...)`；原调用不变。
2. 冻结模型在线短测：A2B-left / demo_clean / seed 100000，单块 50 动作，核对实际 RPC 输入与仿真执行。
3. 从固定版本原始示教重标：先左右各一局，再各 50 局；保留 canonical 的动作、状态与任务文本。
4. RLinf 原 SFT 两次真实更新、完整存盘、重载；正式语言/视觉两分支共用配方。
5. 已将验收通过的正式 SFT 排在 GRPO 后；恢复数据留到第一版 SFT 对照之后。

## 保留的模型合同

Sidney revision `e49e2ab6c11f07511573b67261bd129e88d0a416`；H50/M10、三相机、absolute QPOS14、原 mean/std、内部 32D padding。头图标记，双腕原样。已验收 RPent 起点 `3d2d6798855e7be1c7d88d49730a98653c26ab76`；新版独立分支起点 `d712902bf7f037bb0855f5f36e23fbaecd37b458`。

抓放点始终使用当前原图像素坐标。320×240推理图与640×480训练图由共享绘图器按同一参照尺寸比例绘制并取整；显式尺寸参数仍表示原图像素，已有640×480数据的绘制保持原样。同一子步骤跨H50调用保留原抓放点，新建或修改子步骤时由agent重新给点。

## 来源与选择

- [GR00T 2 附录 G.2](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf)：抓取圆点、释放十字、左洋红右青；从示教夹爪事件提取末端位姿，投影到相机图像。像素大小和 RoboTwin 夹爪事件阈值是本项目显式实现设置。
- [Sidney 模型](https://huggingface.co/SidneyXie/pi05_robotwin)：模型、归一化、动作及 AdamW/学习率配方；训练侧按实际代码匹配其设置。
- [HINT](https://github.com/robot-hint/HINT)：π0.5 全参数视觉提示 SFT 的实现参考；第一版不加入它的 mask attention 方法。
- [Action-Sketcher](https://arxiv.org/html/2601.01618v1)：A2B 左右任务选择依据。沿用已有原生任务与数据。
- [Agentic-Teacher](https://arxiv.org/html/2611.17394v1)：后续真实失败 → 回放前缀 → agent 程序修复 → 成功轨迹 SFT 的恢复数据主干。

## 代码与当前证据

- `inference/`：共享标记器、已验收基线的最小补丁、真实 RPC 短测。
- `data/`：固定原包恢复、夹爪事件/相机投影、匹配语言/视觉数据生成。
- `training/`：原 RLinf SFT 适配、两卡配置、真实更新与重载检查。
- `ops/`：已验证交接机制的本任务参数；本地 `private/` 是现场临时回执，不发布。

当前已确认结果（2026-12-02）：

- 推理：旧分支33项、新版106项CPU测试通过，route无critical/major。真实Codex `gpt-6.1-sol / xhigh`经原生SDK看图选点，一次调用`pi05_act`执行50动作后finish；实收文字与头图核对通过，双腕和state保持原样。本次单调用的`native_success=false`。[实收标记头图](public/agent-policy-head.png) · [接线回执](public/agent-wiring-evidence.json)
- 数据：原生 A2B 左右各 50 局，合计 14,800 帧，raw/marked 已完成；真实 OpenPI loader 已读取 TCP 标注样本。100 局均为单臂一次抓放，左右臂各 42/58 局。
- SFT：物理5/6卡两次真实更新通过，loss 0.0234/0.0259，视觉、语言、action expert及其余参数均测得非零变化；CP2的full_weights与两份分片合计82,869,289,080字节，namespace清理完成。CPU重载813个tensor与保存值逐项精确一致。[更新/存盘](public/sft-acceptance.json) · [精确重载](public/checkpoint-reload.json)
- 接续：GRPO已从CP87恢复并完整存下新CP88。[续训回执](public/grpo-return.json)。23:46:30正式队列启用，waiter PID 729845不变，formal尚未开始；顺序为GRPO到300轮→语言50k→视觉50k→EXPO→RLT。正式输出位于 `/data2/chenyiteng/visual-steering-20261202/`。[排队回执](public/formal-queue-armed.json)
- 发布：训练源码与本批文档已推[同一大仓SFT分支](https://github.com/Yutenji-Nyamu/rlinf_fastwam/tree/codex/visual-steering-sft-20261202)；两RPent分支已推送，旧链提交`a7ff503e73a91619f9d707e1c773811b2bd47f77`，新版`b5a9ab356a8c6f214dc6b876a17a5ae30918eb5d`。[远端核对回执](public/published-rpent.json)

[实现树总文档](../../docs/rpent_robotwin_pi05/visual_steering_20261202/04_BASELINE_AND_ENGINEERING_TREE.md)组织各分支、代码、来源、取舍与依赖；[轻量数据回执](public/data-summary.json)保存100局统计。

细粒度来源见[08 来源矩阵](../../docs/rpent_robotwin_pi05/visual_steering_20261202/08_RECIPE_SOURCE_MATRIX.md)，研究边界集中在[RESEARCH_CAVEATS](../../docs/rpent_robotwin_pi05/visual_steering_20261202/RESEARCH_CAVEATS.md)。
