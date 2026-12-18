# GAR 的动作约束与生成式渲染参考

**首版借 Kimodo 的逐时刻、逐维掩码。** Kimodo-Policy 的小型条件分支留作对照。12 月 18 日方案以[主干接线](04_experiment.md)为准，先直接训练动作专家。下文区分作者实现和候选做法。

## 直接相关的两项

### 1. Kimodo 如何接收任意密度的约束

训练时混合全身关键帧、部分手脚位姿、根部稀疏点和连续路径。第二阶段 25% 的样本组合两种约束，10% 留空。每次去噪时用已知值覆盖相应输入位置，再把二值掩码拼入特征，模型能区分“明确指定为零”和“这里没给”。最终约束误差仍要单独测。[技术报告第 9、11 页](https://research.nvidia.com/labs/sil/projects/kimodo/assets/kimodo_tech_report.pdf#page=9) · [项目](https://research.nvidia.com/labs/sil/projects/kimodo/) · [输入替换与掩码拼接](https://github.com/nv-tlabs/kimodo/blob/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954/kimodo/model/twostage_denoiser.py#L87-L108) · [末端约束](https://github.com/nv-tlabs/kimodo/blob/e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954/kimodo/constraints.py#L328-L360)

GAR 可在同一段专家动作上随机保留几个关键点、单侧手臂、抓手开合或连续片段，也保留空条件。上面的比例来自人体运动研究，机器人采样比例另定。

### 2. Kimodo-Policy 如何接入已有生成模型

作者冻结运动主干与文本编码器，训练控制分支和手部预测头。融合视觉条件后用零初始化投影接入主干。[论文](https://arxiv.org/abs/2611.11554) · [项目](https://kimodo-policy.github.io/) · [冻结与训练参数](https://github.com/kimodo-policy/kimodo-policy/blob/32129c968d62a1eac78b9800916703f377a558a2/model/kimodo_policy.py#L194-L230) · [控制分支](https://github.com/kimodo-policy/kimodo-policy/blob/32129c968d62a1eac78b9800916703f377a558a2/model/modules/controlnet.py#L134-L209) · [滚动预测](https://github.com/kimodo-policy/kimodo-policy/blob/32129c968d62a1eac78b9800916703f377a558a2/model/kimodo_policy.py#L911)

GAR 可保留 π0.5 的动作输入投影，将已知动作和掩码通过小分支加到对应动作位置。首轮先核对空条件能否复现基线。原作注入视觉信息，未来动作条件是我们的迁移设计。

## 另外四项分别解决什么问题

| 工作 | 作者方案与源码 | GAR 可借用的部分 |
|---|---|---|
| [4Director](https://arxiv.org/abs/2610.02160) | 在共同三维坐标系定义相机和物体轨迹，渲染深度控制视频后生成画面。[项目](https://stability-ai.github.io/4director/) · [轨迹](https://github.com/VVeiCao/4Director/blob/eb7b585e703741753e3c86c13911c2be75f61d9b/src/fourdirector/cases/trajectories.py#L101-L157) · [深度合成](https://github.com/VVeiCao/4Director/blob/eb7b585e703741753e3c86c13911c2be75f61d9b/third_party/production_renderer/src/baseline_eval/adapters/v5_rotation/controls.py#L519-L605) · [推理](https://github.com/VVeiCao/4Director/blob/eb7b585e703741753e3c86c13911c2be75f61d9b/third_party/inference/wan_vace/run_inference.py#L507-L563) | 特权函数先明确目标属于世界、抽屉还是夹爪坐标系，以及应在哪一步达到。物体目标还需换算成末端目标，能可靠求逆解时才给关节约束。 |
| [RePix-VFI](https://arxiv.org/abs/2611.33016) | 先生成插帧草稿，再利用预测对应关系从原始关键帧取回观测像素。[项目](https://kaist-viclab.github.io/RePix-VFI_site/) · [作者仓库仍待发布训练、推理和权重](https://github.com/KAIST-VICLab/RePix-VFI/blob/88da406ec20e9f1fa6641f0fd5636803d984aaed/README.md#L95-L101) | 精确已知的关节指令可直接保留，比较同样锚点下简单插值与模型补全的差异。视频中的像素对应方法不能直接充当机器人控制器。 |
| [Kontinuous Kontext](https://arxiv.org/abs/2510.08532) | 把连续编辑强度编码成条件向量。[项目](https://snap-research.github.io/kontinuouskontext/) · [标量编码](https://github.com/snap-research/kontinuouskontext/blob/0da4ad9779da01a29833f9523f7d201d5d797498/model/sliders_model.py#L40-L57) · [训练入口](https://github.com/snap-research/kontinuouskontext/blob/0da4ad9779da01a29833f9523f7d201d5d797498/train_model.py#L984-L1000) | 区分给了多少动作和要求跟得多紧。精确夹爪指令和粗略路径建议可以同样稀疏。首版先做明确锚点，柔性跟随另测。 |
| [Video Models as Generative Renderers](https://arxiv.org/abs/2612.02428) | 综述将场景描述与生成画面分开。[项目](https://genrender-hub.github.io/) · [作者文献索引](https://github.com/GenRender-Hub/Awesome-Generative-Renderers/blob/f3626b2d20e9b76cd4ab8cdb6f0162856dbccfec/README.md#L49-L72)，该仓库提供文献清单。 | 上游描述必须发生的事件，策略补齐动作。分别看指令跟随误差、未给出动作的补全质量和物理执行成功率。 |

## 放物入柜的最小例子

以 50 步动作块为例，假设只指定第 12 步左爪闭合、第 35 步左臂到达柜口。条件与掩码均按 50 × 14 个真实控制量组织，只标相应维度。其余动作由策略生成。已知关节目标与仿真实际到达位姿分别记录，才能识别“指令生成正确，但机械臂被柜沿挡住”。

[现有训练的阶段有效长度](../../../../exports/visual-steering-1202/training/size_worker.py#L25-L38)决定哪些步属于本段。另设条件掩码决定哪些动作已经给出。若采用硬覆盖，补全损失只统计有效且未知的位置，尾部填充和全给定窗口应单独处理。
