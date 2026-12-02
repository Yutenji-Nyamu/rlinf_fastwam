# RPent → Sidney π0.5 视觉指导接线

本目录基于 1 机下载的 RPent `3d2d6798855e7be1c7d88d49730a98653c26ab76` 四份原始文件生成小补丁。保留原预热、RPC、三相机顺序、QPOS14、H50/M10、环境执行与成功返回。

## 工具入口

```python
pi05_act(
    chunks=1,
    instruction="Use the right arm to place the mouse to the left of the stapler.",
    guidance={
        "arm": "right",
        "grasp": [u_grasp, v_grasp],
        "release": [u_release, v_release],
        "frame_id": "optional source frame label",
    },
)
```

像素坐标来自当前原始头图。抓点为实心圆、放点为十字；左臂洋红、右臂青色。`instruction` 与 `guidance` 只作用当前工具调用，多 chunk 时在每张当前头图上重画同一组点。同一抓放子步骤跨 H50 调用继续传入原抓点和放点，持物后仍保留原抓点；开始或修改子步骤时才从新观测选点。仅文字对照传 `instruction`；旧调用两者都不传，原 `prompt` 继续只记日志。

`visual_guidance.render_guidance(rgb, guidance)` 同时供离线数据调用。绘图尺寸集中在同模块；其默认像素值是本工程绘制设置，抓放语义和颜色取自 [GR00T 2 G.2](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102)。

默认尺寸以 640×480 的圆半径 6、十字半长 10、线宽 3 像素为参照，按 `min(width/640, height/480)` 缩放，四舍五入且至少 1 像素。320×240 使用 3/5/2；640×480 保持原数据绘制结果。坐标不缩放，显式尺寸参数仍是原图整数像素（显式线宽仍须为奇数）；默认缩放得到偶数线宽时，多出的一像素放在负坐标侧。JSON 的 `marker_style` 记录参照尺寸、比例及实际绘制尺寸。

## 应用与针对性验证

在服务器上对实验 checkout 使用：

```bash
python apply_inference_patch.py --repo /path/to/accepted-rpent --diff-file /path/to/inference.patch
python apply_inference_patch.py --repo /path/to/accepted-rpent --apply
```

Windows 仅生成 review copy，根代理在服务器执行测试：

```bash
python -m pytest /path/to/inference/test_visual_guidance.py -q
cd /path/to/accepted-rpent
python -m pytest tests/unit_tests/robots/test_robotwin_guidance.py -q
```

首项覆盖标记几何、双臂颜色、原图不变、文字覆盖、NPZ精确保存；第二项沿真实 `pi05_act → policy_input → infer → chunk_step` 接口，使用 CPU 假策略验证有效文本/标记、腕图/state 保留和 QPOS 执行。

## 原 MCP 回合入口

复用原 RPent 命令和本轮指定卡绑定，只增加下面两个环境变量：

```bash
export RPENT_PI05_GUIDANCE_MODE=visual
export RPENT_PI05_INPUT_RECORD_DIR=/path/to/this-run/policy_inputs
```

`visual` 在原 planner 提示末尾加入上述结构化工具用法；`language` 仅要求通过 `instruction` 传当前完整子任务；未设置时原 planner 提示保持原样。RPC 服务每次实收输入在该目录写 `call-XXXXXX.npz` 和 JSON：原始尺寸主图、双腕图、state、effective instruction 和指导元数据。记录位置在服务收到 RPC 后、模型预处理前；元数据字段在送模型前去掉。

真实 MCP 测试由现成 planner 观察场景并选坐标，执行原工具回合，核对工具调用、policy_inputs 和原生结果。记录关闭时不额外写图像。

先做真实模型/RPC短测可直接调用 `rpc_smoke.py`。它复用原 `_init_runtime`、`RoboTwinPrimitives.pi05_act`、`finish` 与 `stop_owned_daemons`，沿用原 VLA 预热后启动仿真的次序。启动参数复用既有环境、权重、任务、seed 和本轮卡绑定：

```bash
cd /path/to/patched-rpent
PYTHONPATH=. /path/to/rpent-env/bin/python /path/to/inference/rpc_smoke.py \
  --task-name TASK --task-config demo_clean --seed SEED \
  --robotwin-assets-path ASSETS --pi05-python POLICY_PYTHON \
  --pi05-rlinf-repo RLINF --vla-model-path SIDNEY_CHECKPOINT \
  --env-cuda-device PHYSICAL_GPU --vla-cuda-device PHYSICAL_GPU \
  --max-episode-steps STEPS --chunks CHUNKS --output-dir RUN_DIR --stdin
```

入口输出 `initial-head.png` 和原始任务文字后保持运行，标准输入接收一行 `{"instruction":"完整当前子任务","guidance":{"arm":"right","grasp":[u,v],"release":[u,v],"frame_id":"initial"}}`。坐标从该图选取；也可用 `--request-json` 传文件。空对象复用旧输入，仅 instruction 复用文字路径。执行后写初末观察、工具结果、原生状态、finish 和输入回执，然后只清理本入口拥有的 daemon。

无交互 stdin 的运行器使用 `--request-json /path/to/request.json --request-wait-seconds 180`。入口先保存初图，再最多等待180秒；读图选点后原子写入该文件。默认等待0秒保持立即读取行为。

## 迁移到新 RPent 的接线位置

最新 `d712902bf7f037bb0855f5f36e23fbaecd37b458` 的源码已单独生成 `latest.patch` 与 `latest_review/`。它将 Sidney 注册到统一 AM 接口，保留 VLA 类型、`pi05_act`、原三相机/QPOS14/H50M10 与模型预热；`pi05_act` 使用新版共同执行循环，因此接入其 `CapturingEnvClient` 预测段记录。共享绘图和实际输入记录与旧分支相同。

```bash
python apply_latest_patch.py --repo /path/to/rpent-latest --apply
cd /path/to/rpent-latest
python -m pytest tests/unit_tests/robots/test_robotwin_guidance.py tests/unit_tests/robots/test_robotwin_guidance_registration.py -q
```

新版模型部署参数为 `--am-backend pi05 --am-python POLICY_PYTHON --am-checkpoint SIDNEY_CHECKPOINT --am-cuda-device GPU --pi05-rlinf-repo RLINF`。其中旧 `--vla-backend/--pi05-python/--vla-model-path/--vla-cuda-device` 已由上游定义为别名；`rpc_smoke.py` 自动使用当前版本的选择字段，可沿用同一短测参数。默认 LingBot 及现有 WAM 的调用保持原路由，工具列表只暴露所选策略。

实现边界、尚待实测项目只在项目 [RESEARCH_CAVEATS.md](../../../docs/rpent_robotwin_pi05/visual_steering_20261202/RESEARCH_CAVEATS.md) 维护。
