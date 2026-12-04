# 当前路由 · 深圳 1 机

视觉指令（12月4日12:48现场）：[本轮统一交付](docs/rpent_robotwin_pi05/visual_steering_20261202/15_REVIEW_DELIVERY_20261204.md) · [实现总览](docs/rpent_robotwin_pi05/visual_steering_20261202/04_BASELINE_AND_ENGINEERING_TREE.md)。首遍1950/2500局；456连接类四路重试＋94语义/格式类一路重试均已启动，已新增96/13局，当前2059局。语义重试复用旧补帧请求并读实际TCP姿态；原动作保留。50任务/180阶段浏览页约11MB，源码已同步私有Sites，发布为本轮最终交付步骤；用户已明确轻量源码/数据上云，完整数据集Release等其确认处理完毕再发。每任务50次自然推理的2500回合候选配置已准备；[并行实现方案](docs/rpent_robotwin_pi05/visual_steering_20261202/16_PARALLEL_COLLECTION.md)复用旧π0.5 GRPO两卡64环境和模型batch。新RPent仍B=1且预测有RPC写锁，接共享合批服务并短测后替换当前100回合队列；12.8天只是未优化单路外推。顺序仍为GRPO300→采集/恢复→完整joint→一次SFT（global32、50k）→原EXPO/RLT；在线短测优先。

GRPO：新FP32主参数训练已到完整CP39，5/6卡继续。256/G8/噪声0.5/LR5e-6/奖励/每轮2次更新/300轮不变；旧CP154保留。新CP1主参数更新、冻结VLM不变，CP2优化器FP32恢复均已验收。独评18/32→CP2 17/32→CP10 19/32→CP20 13/32→CP30 10/32，精度修复成功但任务表现下降，尚未改512或其他参数。[精度修复](exports/dojo-stage-grpo-1129/dec03/precision-launch/README.md) · [截至CP37曲线](exports/visual-steering-1202/public/fp32-grpo-current-1204.png)。

历史现场与其他旧路线保存在[完整归档](docs/rpent_robotwin_pi05/visual_steering_20261202/archive/HANDOFF_before_precision_delivery_20261204.md)。
