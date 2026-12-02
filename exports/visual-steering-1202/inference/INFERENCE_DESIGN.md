# 选点、画图与策略执行

当前主干是 **agent 看图选抓放点 → 固定工具绘图 → π0.5 执行动作 → RoboTwin 返回新观测**。

| 部分 | 当前实现 |
|---|---|
| 选点 | 视觉 agent 读原图、完整任务与状态，输出手臂和原图像素坐标 |
| 画图 | `visual_guidance.render_guidance` 固定绘图；抓取实心圆、释放十字；左臂洋红、右臂青色 |
| 调用 | `pi05_act(instruction=完整子任务, guidance={arm,grasp,release,frame_id})` |
| 模型输入 | 带标记头图、原双腕图、原14维关节状态、有效任务文字 |
| 动作执行 | 原 Sidney π0.5，H50/M10、absolute QPOS14，走原 RPC 和 RoboTwin 执行接口 |
| 下一次决策 | 同一抓放子步骤跨 H50 调用保持原抓点与放点；开始或修改子步骤时才按新观测选点 |

Agent 可以把指令和坐标表达成一行工具调用；绘图实现由工程提供。这里不需要模型每回合重写绘图库代码，也不需要图像生成模型。当前实现直接使用坐标，SAM不在这条最小运行链中。

持物后仍保留该子步骤的原抓点。坐标始终是选点时原始头图的像素坐标；绘图器只缩放默认标记尺寸，以640×480的半径6、十字半长10、线宽3为参照，320×240对应3/5/2。显式尺寸参数仍表示原图像素，实际渲染尺寸写入输入回执。

SAM类组件负责分割物体；掩码可以辅助生成目标候选位置。选哪个物体、放到哪里仍由任务语义决定。相关工作中，[Action-Sketcher](https://arxiv.org/html/2601.01618v1)使用SAM组织目标掩码/位移并由GPT-4o产生子任务与JSON草图；[VP-VLA](https://arxiv.org/html/2603.22003v3)使用VLM与SAM3生成视觉接口。本项目先采用[GR00T 2 G.2](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102)的抓放点接口，训练与推理共用一份绘图函数。

新版RPent已有两个可复用的定位组件：

- [`GroundingAgent.ground(image_bytes, query)`](https://github.com/RLinf/RPent/blob/d712902bf7f037bb0855f5f36e23fbaecd37b458/components/models/molmo/grounding_agent.py)接收图和目标描述，返回`found`、`point_xy`及图像尺寸；坐标是原图`[列,行]`，可直接接本项目`[u,v]`。它支持`codex:<模型>`或API模型，专门负责定位一个可见点，不执行机器人动作。
- [`Sam3Client.segment(image, text_prompt=... 或 point=...)`](https://github.com/RLinf/RPent/blob/d712902bf7f037bb0855f5f36e23fbaecd37b458/components/models/sam3/client.py)调用独立SAM3服务，返回mask、box和score。它的点输入是`[行,列]`，接本项目点时写成`[v,u]`。可先用视觉agent选点，再用SAM3分割该物体，也可直接按目标文字分割。

这两项放在后续定位增强分支。首版让原planner直接输出抓放点，固定绘图器与π0.5接口保持一致。

## 高层怎样连机器人

已验收的历史链是 **RPent codex planner → Codex SDK/app-server → RPent MCP工具 → π0.5 RPC → RoboTwin**。历史成功回合的高层配置是 `gpt-6.1-sol / xhigh`；本轮继续使用这个模型配置。

Codex app-server是这条链的程序接口：RPent注册工具、发送观测并接收工具调用。当前视觉接线改的是RPent工具参数和VLA实收输入；`rpc_smoke.py`先直接调用同一机器人原语完成接线短测。随后真实agent短测使用[简短提示](agent_smoke_prompt.txt)，让高层自己看当前图选点并执行一次原策略调用。`agent_smoke.py`只在内存中把这段文字追加到原system prompt，然后调用原RPent CLI；模型、认证、MCP与机器人生命周期均走现成入口。

## 最新 RPent 接入与记录

最新源码固定在 `d712902bf7f037bb0855f5f36e23fbaecd37b458`。补丁将Sidney加入RoboTwin的VLA backend，通过上游统一 `--am-*` 参数启动隔离策略服务；原 `pi05_act` 接到新版共同执行循环，继续使用原预热、相机、归一化与动作合同。[应用方法](README.md)

新版 `CapturingEnvClient` 保存环境原始观测，并在prediction上下文登记实际有效文字。带标记的策略输入单独由模型RPC接收端保存：`policy_inputs/call-XXXXXX.npz` 保存实收头图、腕图和state，配套JSON保存有效文字、点坐标、来源帧标签与原图hash。两份记录分别呈现机器人看到的场景与策略实际接收的指导图。

仿真和策略继续使用各自已验收的RLinf来源。仿真子进程通过 `RPENT_RLINF_ROOT=/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/lib/python3.11/site-packages` 读取该环境自带的 `rlinf.envs.sim.robotwin`；π0.5仍通过 `--pi05-rlinf-repo` 读取原Sidney工作树。隔离部署目录中的SFT clone用于训练，两条推理进程不靠相邻目录猜选该源码。

本轮服务器CPU回执：旧链33项通过（含标记尺寸缩放）；最新原RoboTwin/AM受影响测试及新增测试合计106项通过。后续结果以运行目录的工具结果、finish、原生状态和实际输入记录为准。

## 真实agent短测参数

提交给现有GPU slot的入口改为 `RPENT_PYTHON agent_smoke.py`，保留其计算/图形绑定和已认证Codex运行环境；本轮任务使用 `place_a2b_left / demo_clean / 100000`。高层与旧验收一致：

```text
--robot robotwin --vla-backend pi05
--pi05-python POLICY_PYTHON --pi05-rlinf-repo ACCEPTED_RLINF
--vla-model-path SIDNEY_CHECKPOINT
--task-name place_a2b_left --task-config demo_clean --seed 100000
--cuda-device SLOT_GPU
--planner codex --model gpt-6.1-sol --reasoning-effort xhigh
--max-turns 100 --planner-timeout-s 4800 --max-episode-steps 10000
--output-dir UNIQUE_RUN_DIR
```

设置 `RPENT_PI05_GUIDANCE_MODE=visual`、`RPENT_PI05_INPUT_RECORD_DIR=UNIQUE_RUN_DIR/policy_inputs`，`PYTHONPATH`指向被测checkout。旧参数名也受最新统一AM入口支持。上述三个上限沿用旧验收；短测提示只要求一次H50调用并观察、finish，不增加任务分解或恢复流程。

对应旧官方路线的完整argv已保存在[agent_smoke_argv.json](agent_smoke_argv.json)，由现有slot传入当前图形环境并执行。代码调用依据是：CLI在运行时取得`RobotSpec`，其`prompts.render("system")`调用已绑定的system factory；包装入口先替换`robots.robotwin.robot_spec.system_prompt`，再进入CLI。`verify_agent_prompt.py`只在CPU上检查该factory绑定并打印回执，不调用planner或机器人。

历史认证路由的路径来源是原验收`run-environment.json`：`CODEX_HOME=/dev/shm/rpent-codex-1003-20261015-g4`，`CODEX_BIN=/data/chenyiteng/deployment-20261015/rpent-pi05-g4/pi05-runtime/lib/python3.11/site-packages/codex_cli_bin/bin/codex`。运行沿用本人已有Codex认证入口，认证材料不写入本目录；源码中`CODEX_HOME`随环境进入SDK，`CODEX_BIN`显式用于选择客户端二进制。

研究边界统一维护在[RESEARCH_CAVEATS.md](../../../docs/rpent_robotwin_pi05/visual_steering_20261202/RESEARCH_CAVEATS.md)。
