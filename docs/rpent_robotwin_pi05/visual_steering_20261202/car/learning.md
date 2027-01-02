# HL · 把终点写清，让开发智能体选择路线

[学习原则，一页给智能体](HL_SHEET.md) · [评估题单](evaluation.md) · [CAR 首页](README.md)

## 翁家翌的做法怎样理解

**先定义交付物、能用的信息和怎样独立评判。解法交给智能体，探索原则可以随证据修订。** 这是我们对几份公开材料的归纳。

- 转笔实验给了仿真、任务、资源边界和独立测试。后续发现摆动也可能提高计数，又让智能体检查真实转圈、速度和整分钟成功率。这是把测量重新对准目标。[起始提示](https://github.com/Trinkle23897/beating-neural-nets/blob/main/prompts/unitree/prompt.txt) · [反馈](https://github.com/Trinkle23897/beating-neural-nets/blob/main/prompts/unitree/followup.txt)
- ImageNet 让智能体选择改法，也明确要求考虑至少五种不同策略、比较分歧样本、冻结后再交独立评测。开发集可反复选版本，另有封存评测。CAR 借这种职责划分，候选数量由问题决定。[实验提示](https://github.com/Trinkle23897/beating-neural-nets/blob/main/prompts/imagenet/6.3/revised.md) · [交卷接口](https://github.com/Trinkle23897/beating-neural-nets/blob/main/prompts/imagenet/6.3/round-2/task.md)
- 逐段比较他的[原探索原则](https://github.com/Trinkle23897/beating-neural-nets/blob/main/prompts/imagenet/6.3/original/explore-policy/SKILL.md)和[修订版](https://github.com/Trinkle23897/beating-neural-nets/blob/main/prompts/imagenet/6.3/revised/explore-policy/SKILL.md)，原来的两类记录和五条原则都保留，增加五种情况下如何选下一项实验。例如多个办法的选择几乎一致时，先找本该出现分歧的输入，检查信息在哪一步消失。
- 翁把学习对象扩展到策略程序、观测表示、反馈、回放和更新机制。我们把“执行程序学会了什么”和“开发者更会选什么实验”分开保留。前者进 CAR，后者进学习原则，测试时只带冻结的执行程序和必要参数。[Learning Beyond Gradients](https://github.com/Trinkle23897/learning-beyond-gradients/blob/main/learning-beyond-gradient.en.md)

## 主参考与取舍

|问题|借什么|CAR 的选择|
|---|---|---|
|怎样探索|翁家翌的成败比较、不同解释、小对照和删减|写清要交付什么，课程、表示和算法自由。|
|怎样落到机器人|RUHL 从可见观测找出共同物理误判，复测共用模块的其他任务。[原则](https://github.com/xwzhang221/RUHL/blob/main/harness/explore_policy_skill.md) · [验证流程](https://github.com/xwzhang221/RUHL/blob/main/docs/workflow.md)|使用自己的 RT2 公开工具。Astra 在运行时能推理，CAR 不调用模型。某局退步先复现并查影响范围。|
|怎样选跨题版本|UniCraft 比较同一批具体案例，检查受影响的旧成功，区分换场景和换任务。[§3.2](https://arxiv.org/html/2611.26376v1#S3.SS2) · [表 5](https://arxiv.org/html/2611.26376v1#A1.T5)|第一组实验先固定 Astra 和通用提示，只改共享程序。看改版能否减少上层负担。|

## CAR 多问一句

**这次程序究竟替 Astra 做了哪个判断，换个要求还能听从吗？** 例如落点已经说明，执行器自己推断越沿高度，省去了上层给高度的动作。如果上层另外指定从左边绕，照旧走右侧也能投放成功，完成任务和服从要求要分开计。用同一初态两种可行要求都通过检验服从，换题后再测复用。

每次变更都可从失败、一个过长的成功局或一个不必要的指令开始。程序可用几何、搜索、数值控制或其他办法。这里不预设技能树、练习顺序或必须从抽屉开始。

## 哪些只借一个概念

[ChunkAct](https://arxiv.org/html/2610.18874v1#S3) 参考连续执行和失败交还。[ReKep](https://rekep-robot.github.io/) 参考空间约束。[AWE](https://arxiv.org/html/2307.14326v1#S4) 参考去掉冗余点。三者都不规定 HL 的学习过程。

## 0.2 决策记录

从 0.1 的指定练习路径转为目标和证据优先。原案例继续放在[实验备选](pilot.md)。后续一条经验要能回答何时触发、下一项最有信息的实验是什么、什么结果会让它失效。若只对一题有效，留在该题记录里。要检验原则本身有无收益，固定开发题、起始程序、时间与仿真预算，分别用原版和修订版独立开发，再比较下一道新题的表现。当前还没有这样的 CAR 对照。
