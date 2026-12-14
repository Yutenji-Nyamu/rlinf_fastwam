# 第一帧和三相机输入的实测

- [引擎复用后续上机结果](148_FULL_WIDTH.md) · [三相机误差定位、材料与去残影对照](149_SPATIALRT_PARITY.md)

2026-12-14 · [模板与运行方式](146_SIMULATION_TEMPLATES.md) · [分段计时和逐帧误差](sim-261214-templates.json) · [首版画面对照](145_SPATIALRT_DOJO.md)

## 抽屉启动的时间花在哪里

每一局重置时依次创建场景、摆放资产、生成第一份观测，然后才进入 50 个动作。计时包围原入口，保留 32 SPP、原始物理步和相机。各子项是嵌套时间，不能全部相加。原先 209–241 和 166–187 秒来自另一批建场。

|参考组|建场 s|首次 get_obs|其中任务初始化 setup_demo（与 get_obs 分开）|装机器人 / 装相机 / 稳定检查 s|
|---|---:|---:|---:|---|
|12 局独评|164.93|146.48，88.8%|6.32|0.93 / 2.32 / 0.72|
|8 局 GRPO 采样|128.90|116.15，90.1%|4.72|0.63 / 1.96 / 0.49|

独评第二局中，四路 take_picture 耗时 10.19 秒，取回图像约 0.05 秒。提前只保留策略三相机后，独评首次观测 141.38 秒里，第一台（左腕）137.37 秒、第二台 1.52、头相机 2.21；GRPO 分别为 102.27、2.19、3.00。第一台相机可能承担当次场景的公共准备，当前计时没有分离编译、建加速结构和 GPU 等待。每局第一帧都慢，删一台排在最后的冗余相机无法解决大头。

[RoboScope-Kit](https://github.com/MINT-SJTU/RoboScope-Kit) 有 RoboTwin、RoboDojo 两条接入线。前者会复用进程内 SAPIEN 引擎与渲染器、缓存网格，也提供[集中原生渲染](https://github.com/MINT-SJTU/RoboScope-Kit/blob/3effeff4cd97e01f4f7d05692639adbb3631ca1e/benchmarks/robotwin/CENTRAL_RENDER.md)。后者可以在多个 CPU 仿真进程间共用少量渲染服务，主要动机是释放显存。复用工厂后仍需创建独立场景和相机。[启动器源文件](https://github.com/MINT-SJTU/RoboScope-Kit/blob/3effeff4cd97e01f4f7d05692639adbb3631ca1e/benchmarks/robotwin/roboscope_robotwin_launcher.py) · [本项目分解](../../../exports/visual-steering-1202/ops/sim_profile_build.py)

### 引擎复用对照待上机

[单变量对照脚本](../../../exports/visual-steering-1202/ops/sim_engine_test.py)以 TE 的 pool 和 TG 的 setup 为基准，只改变进程内 Engine 与 SapienRenderer 两个工厂对象的复用。每局仍创建独立 scene。TG 直接读上一轮同一份 group.npz。计数的预期是独评复用 11 次，采样 7 次。比较每局首帧、总耗时、峰值、像素和动作数据。两卡空闲时的独立入口为 `python ops/sim_engine_test.py <新建的输出目录> <profile58目录>`。目前仅通过本地 CPU 隔离测试，未改服务器默认。下一步可用跨进程集中原生渲染，分别看退出时释放显存和第一帧耗时。

## 放瓶相机怎样一步步改

[SpatialRT](https://github.com/SHAILAB-IPEC/SpatialRT) 有 Isaac Lab / RoboLab、MuJoCo / MJX 以及飞行仿真的接线。当前源码没有找到对这两个任务库即插即用的适配。这里运行的是 Isaac Sim 5.1 自建相机管理器，观测结构和 [RoboLab 示例](https://github.com/SHAILAB-IPEC/SpatialRT/blob/3efb6ca85f67396130b714274e786a7a793dde11/examples/simulators/isaaclab_robolab.py#L25-L46)不同。复用动态网格注册、位姿批处理和 SplitSpace 渲染。相机内外参、图像顺序、背景深度和视角相关的材质仍要从 Dojo 对接。

独评布局 0，三路 640×480。仅用第 0 步给可见网格取色，另取第 50、100、150、200 步验证。移动腕部的空场景仍由原生相机逐帧生成，固定头图只用第一张背景。图像项为各通道绝对差均值，取值范围 0–255。动作固定状态、指令、噪声、FP32 策略和批量，每步比较未来 50 个动作中两臂共 12 个关节的均方根角度差。

|配置|头图|左腕|右腕|三路替换后的动作差|
|---|---:|---:|---:|---:|
|原生复拍|2.11|2.49|1.69|0.55°|
|简化网格与首帧校色|9.62|24.52|10.06|4.76°|
|加桌面遮挡|9.03|24.20|10.06|4.73°|
|同一连杆重投影|8.14|23.07|2.43|4.15°|
|左腕再从头图补瓶身颜色|8.14|13.89|2.43|3.68°|

1. 桶画到桌沿前方。当前 Kit 会话里，给已经初始化的相机后加深度读取，没有拿到可用深度。沿用场景文件中的桌面范围和 0.765 m 高度求像素射线交点，给上游背景深度缓冲传厘米值。诊断代码中的桌面坐标特指这一个布局。后续应在相机创建时注册[原生深度](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/py/source/extensions/isaacsim.sensors.camera/docs/index.html)。
2. 近景缺纹理。现在按连杆 ID 把当前表面点变换回同一部件的首帧坐标，只有 ID 和深度都能对应才用首帧颜色。右腕的轮廓和瓶身字样明显恢复。第 150 步左腕看到浅色瓶子，第一张腕图没拍到瓶身。只把头图中该瓶的初始颜色补给它，该帧误差从 48.60 降到 17.19。
3. 仅换双腕，动作偏差由 2.73° 降至 1.34°。仅换头图还有 3.72°。三图换完，第 50、100、150、200 步偏差为 3.67°、2.71°、1.66°、5.53°。优先核对第 200 步头图的可见材质、阴影和遮挡。检查上游 [RoboLab 纹理与静态前景处理](https://github.com/SHAILAB-IPEC/SpatialRT/blob/3efb6ca85f67396130b714274e786a7a793dde11/spatialrt/adapters/robolab.py)及 [SplitSpace 阴影实现](https://github.com/SHAILAB-IPEC/SpatialRT/blob/3efb6ca85f67396130b714274e786a7a793dde11/csrc/splitspace_kernels.cu)，按真实部件分配投影物。腕相机还需替换空背景生成方式。

## 一张图与整轮的速度

|尺度|当前测量或估算|
|---|---|
|单张头图|简化网格完成、已知姿态和背景，基础 GPU 合成约 0.183 ms。加入 ID 检查和重投影后，单张约 0.82 ms|
|4 组 × 三相机|原生 4 个环境绘制、取图、整理约 187.8 ms。新算法在 GPU 上对同一布局的 4 个时刻进行合成，三路合计约 5.28 ms，头 1.97、左 1.66、右 1.65。尚未计入逐帧背景、场景上传、观测拼装和回传。两项边界不同|
|12 月 4 日独评|取一次约 830 秒的历史评测波次为例，渲染约 436 秒。若能把绘制和取图整体提速五倍，约为 481 秒，减少 42%。这部分全部消去的理论下限约 394 秒|
|12 月 4 日 GRPO 采样|每波约 467 秒，执行期绘制 27–31 秒。若该段快五倍，约为 442–446 秒。重置和物理仍各约 110 秒|
|12 月 1 日 GRPO 整轮|256 局阶段奖励历史样本 983.13 秒，执行期渲染 65.86 秒。若该项快五倍，降到约 930 秒，减少 5.4%。该项完全消去时还能剩 917 秒|

算例只替换一项，用总耗时减去该项耗时的 80%。[原始独评和采样分项](sim-261214-native-times.json)及[旧版整轮口径](142_SIMULATION_SPEED.md)。减少启动批次数、改变显存容量、重置预热或训练时间均不在上述估算内。正式输入继续使用原生相机。

[采集](../../../exports/visual-steering-1202/ops/sim_spatial_capture.py) · [背景和重投影](../../../exports/visual-steering-1202/ops/sim_surface.py) · [三路比较](../../../exports/visual-steering-1202/ops/sim_spatial_render.py) · [独立入口](../../../exports/visual-steering-1202/ops/sim_spatial_refine.py) · [策略对照](../../../exports/visual-steering-1202/ops/sim_trial_policy.py)
