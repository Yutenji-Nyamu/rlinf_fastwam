# GRPO精度修复与从头重训

用户已确认：从原始Dojo π0.5重新训练，只改更新精度。旧实验停在完整CP154，日志与权重保留；新部署为`bottle-time256-fp32-56`，仍只使用物理5/6卡。

## 问题和改法

BF16保存的数值间隔较大。若参数约为0.1，相邻BF16数约差0.000488；Adam算出的微小更新写回BF16时可能又变回原值。多次小更新就无法积累。旧CP148实际动作专家BF16矩阵仅4.57%元素相对起点改变，Adam一、二阶动量也为BF16。

改后用**FP32保存可训练主参数、梯度和Adam动量**，计算时仍按原模块使用BF16或FP32。每次小更新先存进精细的FP32主参数，累计足够大后，BF16计算副本也随之变化。冻结视觉语言模型保持原值；不把全模型计算改成FP32。

依据是[RLinf相同路径的issue #1649](https://github.com/RLinf/RLinf/issues/1649)及[PyTorch FSDP MixedPrecision/CustomPolicy](https://docs.pytorch.org/docs/stable/fsdp.html)。没有直接打开上游只支持NO_SHARD的专用FP32MasterAdamW开关；复用现有FULL_SHARD的120个包裹单元和原生AdamW。

## 精确改动

| 位置 | 改什么 |
|---|---|
| `fp32_master_policy.py` | 先记录原120个FSDP单元的计算dtype；仅提升requires_grad参数存储到FP32，为每个单元配置原计算dtype/FP32梯度规约 |
| `strategy/fsdp.py` | 仅在新开关`fp32_master_native`启用时调用该策略；旧配置不变 |
| `openpi_action_model.py:get_suffix_out` | 保留原Gemma输入转换：主参数dtype不再能代表计算dtype，所以按初始化时记录的dtype转换suffix activation |

首轮接入时Gemma原判断读取到了FP32主参数，跳过原BF16激活转换，导致`float != BFloat16`。已补回上述输入转换，原owner归档异常并接续重启。

## 保持的训练设置

| 项目 | 数值 |
|---|---|
| 初始化 | 原始`dojo-pi05-arx-x5-seed1-59999-pytorch`，resume=null |
| 每轮采集 | 256局，G=8，128并发分两波 |
| 策略采样 | 原噪声0.5，动作H50，原每局700步 |
| 优化 | LR5e-6，actor global3584/micro32，每轮2次更新 |
| 奖励与预算 | 原bottle_stage_time，300轮 |
| 计算与资源 | 原BF16/FP32分模块计算，FULL_SHARD，物理5/6卡 |

CPU已验证120单元映射；取真实q_proj的10万元素、同一梯度连做10步，BF16只有4418个元素改变，FP32为10万个，Adam动量为FP32。

**实际首轮已通过：** 12月3日23:54完整保存CP1，两次Adam更新。原BF16动作专家矩阵311,427,072个元素中，311,425,662个FP32主参数已有净变化（99.9995%）；转换成BF16计算视图后7.94%已有可见变化。两份优化器分片的一、二阶动量均为FP32且有限；冻结VLM与原加载结果逐值相同。未使用lm_head单列，其step0和零动量符合未参与前向的状态。[实际检查点核验](first-update-verified.json)

当前新起点固定独评18/32；后续沿既有独评跟踪任务成功率。

**续训也已闭环：** 在线采集短测00:09交还两卡，00:11从CP1加载，00:41:23完整保存CP2。实际两份Adam状态的有效step均为4、动量为FP32且有限；q_proj主参数保持FP32。[续训核验](resume-verified.json) · [核验脚本](verify_resume.py)

执行入口：[安装脚本](install_precision.py) · [CPU验证](cpu_precision.py) · [激活兼容修复](restart_dtype_fix.py) · [读取真实首个检查点](verify_first_checkpoint.py)。底层仿真异常仍沿原owner识别、归档、清理和完整检查点恢复，不另起看护系统。
