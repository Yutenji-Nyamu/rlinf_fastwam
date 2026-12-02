# RoboTwin π0.5 视觉指导接口

这个接口把执行臂、抓点、放点和任务文字传给现有 Sidney RoboTwin π0.5。模型继续使用三路 RGB、absolute QPOS14 动作、H50/M10 推理和检查点自带的归一化参数。

## 发送指导

使用已配置好的 RPent/RoboTwin 环境与已验收的 Sidney 转换权重。RPent `d712902` 选择 `--am-backend pi05`；已验收的旧部署使用 `--vla-backend pi05`。

下面是工具调用形式。先看当前原始头图，把 `acting_arm` 设为 `left` 或 `right`，按原图像素填写 `[u, v] = [列, 行]`。`complete_instruction` 写明执行臂、目标物体和放置位置。

```python
pi05_act(
    chunks=1,
    instruction=complete_instruction,
    guidance={
        "arm": acting_arm,
        "grasp": grasp_uv,
        "release": release_uv,
        "frame_id": source_frame_id,
    },
)
```

工具在头图副本上画实心抓取圆和释放十字：左臂用洋红色，右臂用青色；腕图和机器人状态保持原样。同一抓放子步骤的每次 H50 调用都传入原抓点和放点，持物后仍保留原抓点。开始或修改子步骤时，才从新观测选点。标记接口依据 [GR00T 2 附录 G.2](https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf#page=102)。

默认尺寸以 640×480 为参照：圆半径 6、十字半长 10、线宽 3 像素；按图像宽高缩放比例的较小值缩放并取整，320×240 对应 3/5/2。坐标始终使用原图像素。显式传入绘图器的尺寸仍按原图像素解释；输入回执记录实际绘制尺寸。

`RPENT_PI05_GUIDANCE_MODE` 选择规划器提示：`visual` 加入选点指导，`language` 要求完整文字指令。仅文字调用传 `instruction`、省略 `guidance`。两项都省略，便沿用环境原任务与原图；旧 `prompt` 参数继续只写日志。

## 查看输入与结果

启动策略服务前，把 `RPENT_PI05_INPUT_RECORD_DIR` 设为本次运行的 `policy_inputs` 目录。每次 RPC 保存一个 NPZ，包含实收头图、腕图和状态；配套 JSON 保存有效文字与指导元数据。这些记录位于模型预处理之前；环境观察记录继续保存场景原图。

单次接口检查执行一个 H50 动作块，观察结果并记录 `finish`。任务是否成功读取环境的 `eval_success`。服务器 CPU 验证中，旧分支通过 33 项检查（含标记尺寸缩放），最新分支通过 106 项受影响检查。真实 agent 检查沿用 `gpt-6.1-sol / xhigh`。

[设计与运行细节](INFERENCE_DESIGN.md) · [研究说明](../../../docs/rpent_robotwin_pi05/visual_steering_20261202/RESEARCH_CAVEATS.md)
