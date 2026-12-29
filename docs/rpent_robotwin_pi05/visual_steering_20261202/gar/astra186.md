# GAR 186 · Astra 直接控制五题，再比较 GAR

**更新**　正式工具以[恢复后的 RPent 实现和实图联通回执](astra186/rpent-return.md)为准。下面的 `move` 只是早期独立动作实验。原环境的执行功能、监视器、原生判分仍保留。PC 负责真实模型请求，服务器执行白名单工具。旧服务器登录失败已从这条链路移除。

**第一段实测**　12 月 29 日，使用本会话可用的 GPT-6.3 Astra 独立规划实例，输入抽屉 0 号三机位首帧、标定、原句、两臂末端状态和桌面高度近似值，明确只做接近。没有提供后续图像、专家目标或成败。模型一次输出 `move(45, 'right', xyz=[0.085,-0.135,0.91], wxyz=[0.5,0.5,0.5,0.5], opening=1)`。在同景 [CPU 数值逆解回放](astra186/segment.py) 上执行 45 步，最大位置逆解误差 0.03 mm，物品未被碰动。实际右手 TCP 从 [305,−193,941] 到 [88,−15,911] mm。[原始回执](x185/eeprobe186.json) 中的 complete 为 false。此次只证实一次动作传递，尚未完成任务。

另用 [服务器 RPent 直连](astra186/first.py) 请求同一首帧，120.1 秒超时。原项目临时推理环境已不在，当前客户端状态为未登录。两条调用渠道分开报告。首段没有可比的 SDK 耗时，五题各 48 尚未启动。恢复直连后，先跑一个完整闭环核对指令、末端实际误差、调用及整局时间，后续先以分段为主，单动作用同景对照。

[既有三种上层模型](agentplan186.md) · [五题各 48 景](x185/native48.json) · [工具和控制循环](astra186/direct.py) · [评测入口](astra186/panel.py) · [离线测试](astra186/offline.py)

**先测 GPT-6.3 Astra 直接控制。** 每轮给三张图、相机标定、实测双手状态、任务原句、剩余步数和上一轮目标。模型可一次发一个动作或一小段指令。控制器只负责插值和调用 RoboTwin 的逆运动学。随后把同一组目标交给 X-GAR，测能否用更少的目标和更少的上层调用完成任务。

## Astra 究竟写不写代码

取决于给它的工具。以下分清模型版本和各工作的实际接口。

| 依据 | 怎么控制 | 取舍 |
|---|---|---|
| [GPT-6 Astra 早期实验](https://arxiv.org/html/2609.24170) | 每次调用 move_eef，位置、姿态、夹爪均可只填一部分，两臂可同时动，底层检查并规划 | 只指定要变的量 |
| [WEDex](https://arxiv.org/html/2612.40532) · [实现](https://github.com/worldEngineDev/WEDex-Harness) | GPT-6.3 Astra 看三机位和状态，调用定位、手臂和手型工具，实机 149/330 | 复用标定和实测反馈 |
| [RUA-Arena](https://arxiv.org/html/2612.37516v2) | 包括 GPT-6.3 Astra。统一末端目标，机器人的运动学在接口内部处理 | 对照时固定工具和可见信息 |
| [PyRUA-Coder](https://arxiv.org/html/2612.17172) · [Fast-RUA](https://arxiv.org/html/2612.06021#S3) | 一行程序能表示一个动作，几行能串起一段。Fast-RUA 可持久保存函数和变量 | 首测只解析动作，不执行任意 Python。调用次数能直接比较 |
| [Robo-Pi](https://arxiv.org/html/2612.38661) · [PRIORA](https://arxiv.org/html/2612.22936#S3) | 前者可跨轮保存程序，后者让 Astra 6.3 看投影、保留或改写策略动作 | 187 另测常驻检查与草稿审阅 |

## 本项目可用的入口

- [RPent 规划器](https://rpent.readthedocs.io/en/stable/rst_source/guides/configure_planner.html)支持 Codex SDK 接本地 MCP。[早期项目入口](../../RUN.md)曾用 6.1 Sol。[工具扩展](../../../../exports/visual-steering-1202/inference/agent_tools.py)已有看当前阶段、注册监视器、连续执行策略和头图定位。[历史机制](../10_AGENT_TOOLS_AND_RECOVERY.md)是按 π 的 50 步监视，留作策略审阅对照。
- 本次走更短的 [RPent 单轮调用](astra186/first.py)，沿用[恢复教师传图和结构化输出](../../../../exports/visual-steering-1202/inference/generate_teacher_program.py#L171)。每轮有独立请求，没有历史程序环境。模型标识来自 [GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra)。历史 [6.2 Sol 的服务器目录差异](../24_CODEX_QUOTA_AND_MODEL_CHOICES.md)说明需单独记录实际可用入口，严禁静默换模型。
- [旧 Fast-RUA](baselines183/command183.py)以指垫为参考点，有 14.3 cm 偏移。[旧抽屉几何卡](baselines183/ruaprompt.py)提供了操作提示。新五题使用 [X 的 EE](baselines183/rtcase.py)和 [182 取图](record182.py)，不注入柜沿高度、标准抓法、专家函数、物品真值和成功答案。固定函数可做离线教师及单列的额外对照。

## 一套动作，两个模式

```python
move(36, 'left', xyz=[-0.12, -0.03, 0.88])
move(44, 'left', xyz=[-0.12, -0.03, 0.88], opening=0)
move(72, 'left', xyz=[-0.12, -0.03, 0.98])
```

这是格式示意。单动作每次只允许一行，执行后看新图，下一轮步号从 1 重算。分段每轮允许最多 12 行，按到达时刻排序，同一时刻可以动两只手。时间范围为剩余步数与 160 之中的较小值。单动作与分段共用一份解析、状态和执行器。分段内同一只手的位置和旋转分别在各自相邻目标之间插值。需要保持到闭合结束，应在第 44 步显式重复位置。

- `xyz` 是世界系末端位置，单位米。物理四元数 `wxyz` 用最短弧插值。夹爪 `opening` 在指定步切换，0 闭、1 开。未给字段保持上一目标。手腕的局部 x 旋转到世界系后乘 0.12 m 加至 EE，得到 TCP。相机输入附当前 TCP，现场读取再核对偏移。
- 两臂按左右顺序各 8 个数，执行 `take_action(..., action_type="ee")`。[同一批关键目标](astra186/direct.py)可调用 `as_goals(points, xmodel.encode)`，由 [X 专用编码](x185/xmodel.py)处理四元数槽位，再交给 [X186 的独立掩码](x185/goals186.py)。保留相同的字段、目标数与时刻。
- 每次重新取图都算一轮决策。分段多个目标仍只需一次模型请求。规划耗时含 PNG 编码、SDK 启动、网络及模型响应。每局另记取图、执行、重置、含落盘的总耗时、限步、非法输出、超时、官方首次成功和静置 200 个物理小步后的状态。模型给出目标数与实际执行步数分列。

## 怎样验证和复用

本地 `python -B astra186/offline.py` 只用 NumPy、Pillow 和模拟回复，覆盖[原版 X 清单](x185/native48.py)的全部 240 个编号、两种控制模式。另用合成题库验证 240 份轨迹能落盘并断点续跑、重复运行不会二次发请求。测试还包括旋转后 12 cm 偏移、夹爪时刻、越界和非法代码、超时、真实掩码的 xyz 和夹爪。**这些验证没有发出模型请求，也没有产生物理成绩。**

在已有五题环境中导入 `rollout182`、`record182`、`rtcase`。把 `astra186` 加入模块路径，下例说明对接方式。运行方提供已经确认模型和推理档的 RPent 配置以及输出路径。单动作与分段用独立输出目录。

```python
from direct import planner
from panel import run_panel
from rpent.planner.codex import run_probe_turn
import rollout182

ask = planner(run_probe_turn, config, selected["model"])
report = run_panel(rollout182, ask, output, model=selected["model"], effort=effort,
                   single=False, max_turns=budget, cases=[("put_object_cabinet", 0)])
```

省略 `cases` 才遍历五题各 48 局。沿用题库哈希、初景、原句、限步和判分，记录首胜后仍跑剩余题。每局 `result.json` 保留任务、模型、模式、目标与计时。每轮 `turn-*.npz` 保存三机位、初始姿态、逐步 EE 指令和实测姿态。上层只看真实执行前可见的信息。

**[187 训练计划](agents187.md)**　Fast-RUA 用 GPT-6 Astra 在含 RT2 的四个仿真器采到 2,793 条轨迹、33,932 次决策，再做短程序监督微调，是直接参考。[数据方法](https://arxiv.org/html/2612.06021#S3) 本项目先保留成功、稳定、有效的结构化目标和现场观察。按初景隔离训练与评测。另用开发场景采样，固定 48 景只做留出对照。小模型先试 Fast-RUA 程序、PEAR 单步迁移，再按失败分布选择是否微调。Ora 用短阶段文字和稀疏目标训练，连续五步动作保留独立对照。
