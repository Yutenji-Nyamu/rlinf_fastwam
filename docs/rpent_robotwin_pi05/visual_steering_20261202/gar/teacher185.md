# 185 · 抓姿特征学了什么，未来视觉教师能否替换

[抓姿方案](grasp185.md) · [未来标签怎么取](when185.md) · [预测方法](future185.md)

## GraspGen-X 的 320 个数表示什么

**训练问题是“这把夹爪按这个位置和朝向闭合，能否稳稳抓起这个物体？”** 生成器对每组物体和夹爪提出 2,000 个候选，仿真给出成败。判别器按正负各半取样，用二分类交叉熵学习给候选排序。夹爪描述包含手指从张开到闭合会扫过的空间。训练标签只区分抓取成败。[CVPR 2026 原文 §3–4](https://openaccess.thecvf.com/content/CVPR2026/papers/Han_GraspGen-X_Cross-Embodiment_6-DOF_Diffusion-based_Grasping_CVPR_2026_paper.pdf#page=3) · [采样](https://openaccess.thecvf.com/content/CVPR2026/papers/Han_GraspGen-X_Cross-Embodiment_6-DOF_Diffusion-based_Grasping_CVPR_2026_paper.pdf#page=5) · [损失代码](https://github.com/NVlabs/GraspGenX/blob/main/graspgenx/models/discriminator.py#L454-L474)

按[项目已核的发布配置](https://huggingface.co/adithyamurali/GraspGenXModel/blob/main/release/dis/config.yaml)，候选抓姿 256 维、物体点云 512 维、夹爪 512 维。拼接后经 `1280 → 640 → 320 → 1` 得出一个分数。GAR 拟取第二次 ReLU 的输出 `prediction_head[3]`。这 320 维共同描述**物体、夹爪与抓姿是否匹配**。模型没有给各维指定接触点、夹力、滑脱方向或任务意图等标签。[输入融合](https://github.com/NVlabs/GraspGenX/blob/main/graspgenx/models/discriminator.py#L449-L459) · [评分头](https://github.com/NVlabs/GraspGenX/blob/main/graspgenx/models/discriminator.py#L259-L265)

同一物体换个夹角，两把可能都成功，打分相近，内部表示仍可能不同。若只换进场路线，闭爪时三路输入完全相同，判别器输出也相同。[104 号握把](evidence/compare170_182.csv)应在两路分开的时刻监督路线。用这 320 维教 GAR 是项目候选，原文评测的是抓姿排序。

## 未来教师可以换，已有同设定对照

| 原文与控制条件 | 同组选项与任务成功率 |
|---|---|
| [LaST 1.0 §4.2 图 3a](https://arxiv.org/html/2611.23974#S4.SS2) · RLBench 同 10 题，固定策略和优化设置。预测双腕 +2、+4、+6、+8，冻结目标编码器，每个视角每个时刻 16 个向量 | VGGT-Ω 原生汇总向量 **92.0%**，同模型完整特征池化 89.6%，Uni3D-g 87.8%，Wan 2.2 VAE 85.4%，DINOv3-H+ 83.6%，无未来监督 81.8% |
| [Foresight Forcing §4.4 图 3](https://arxiv.org/html/2611.30963#S4.SS4) · LIBERO-Plus，同数据各训 10 轮，+16，预测对齐前后两帧的特征变化，每组只改一项 | 换教师，VGGT **84.5%**，DINOv3 83.4%，π³ 82.9%。固定 VGGT 换目标，变化量 **84.5%**，当前特征 83.2%，未来特征 81.2%，关闭蒸馏 82.3% |

**怎样知道学到了空间关系？** LaST 冻结策略，用线性模型从策略预测的未来特征读出末端到物体接触相关点的三维相对位置。每题另取 50 条示范测试。VGGT-Ω 汇总向量、完整特征池化、DINOv3-H+ 的平均误差分别为 **0.23、0.29、2.69 厘米**。[LaST 表 5](https://arxiv.org/html/2611.23974#S4.SS2)

**对 GAR 的建议。** 带标定 OmniVGGT 可沿用当前帧教师，直接的标定收益见 [SLA 表 10](https://arxiv.org/html/2611.08373)。若考虑替换未来教师，优先对照 VGGT-Ω。固定同一批分叉时刻、相机和读出方式，先看两条路线在压缩后的标签中还能否区分。换教师与改成预测变化量分开比较。
