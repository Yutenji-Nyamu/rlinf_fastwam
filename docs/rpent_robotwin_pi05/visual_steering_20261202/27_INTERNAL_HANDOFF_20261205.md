# 内部接续 · 2026-12-05

用户入口00，完整要求表21。最终回复直接给本地网页、现场数、解释与Git，不要求用户先读工程文档。

## 方向与入口

一份视觉＋细语言joint，一次Sidney π0.5 SFT：global32、micro16×2卡、累计1、50k。之后50任务前后评价，再原始Dojo权重、FP32、终点1/0、256/G8 GRPO。旧CP47保留。只用物理5/6卡。

SZ1本人chenyiteng，固定host key。B=/data/chenyiteng/deployment-20261202/visual-steering56；D=/data2/chenyiteng/visual-steering-20261203/robotwin50。动态数运行ops/current_delivery_1205.py。

本地http://127.0.0.1:9045/；状态/曲线/status.html；图片E:/robotwin-review-20261204/site-v2。12-05 13:18快照150条全部目标复核完成，1748张WEBP约21MB。已浏览全50任务概览并实际打开柜子页。三轨迹/任务，多帧直接展开，禁止Sites和聊天内嵌。

14:17快照自然成功380、恢复33、未恢复82、基础设施74；目标复核692/2500（13错误待后续重试）。数据盘余7330.6GiB，RAM可用1732.3GiB/总2015.5，CPU128线程/load1约44。自然目录14:10约345GiB。此刻任务尾批GPU5只有模型、GPU6还9环境，满载证据用14:03的16+16与75.3/70.2GiB；说明测量时间，不把容量当当前活跃数。

## 采集与修复

自然16环境/卡、恢复最多10/卡。按需加载原cuRobo使单环境6.4→4.1GiB；共享策略8548MiB。13:10实测16+16环境76077/75572MiB，84%/100%。旧评估每卡一个进程管理32环境，本方案每环境一个进程。lazy_curobo实测20动作状态差0、三初图MAE0、原规划器调用Success。

owner最初3711092；操作前重核UID/cmd。新增scene_points曾触发原Actor整数矩阵×浮点scale错误，部分回合0动作退出。已用浮点副本计算相同变换，CPU回归和真实handover_block一步记录均通过。

ops/requeue_scene_capture_failures_1205.py已完成排空并只归档该错误且0动作的43份done.json，由原owner补采；receipt状态handed_to_existing_owner。新16+16波次已执行新动作并新增自然成功，无停留的SIGSTOP协调器。

重复取图优化已通过：同20动作34.635→14.836秒，三图/状态/动作差均0；13:45已把RPENT_REUSE_CAPTURE_RGB默认设1，新环境生效，显式0可关闭。回执results/capture-rgb-reuse-1205.json。probe需独立子进程，单进程反复make_env会异常退出。16环境长任务墙钟改max(1200,3×原动作上限+300)秒，动作上限不变。

## 标注与几何

原2500初标齐，本轮目标复核尚未全齐。父2247393已恢复，target-full-hold-1205.json为resumed；14:03为574 reviewed、12待重试。先150展示，再2500两遍；TARGET_REVIEW_COMPLETE才是本轮全量证据。已接ops/finish_target_errors_1205.py在父任务完成后处理剩余连接错误，再对剩余语义问题升级Sol一次；仍未决写needs_specific_review，不清pending冒充完成。动态数见current-delivery回执。

模型选对象/手/阶段/语义；TCP和已有功能点由程序投影。旧H5无Actor位姿，但ZIP有seed.txt、_traj_data、scene_info。3个初景验证相机一致；药瓶垫、挂杯杆2条静态API目标已应用。移动锅不能套初始点。新增逐动作保存Actor位姿与功能点，转换至native sidecar，模型返回point_id+frame再投影；不进入agent观察。

圆点操作对象，十字当前到达/作用目标，左洋红右青粗黑边。画外保留原UV＋边缘十字/方向语言；旋转由语言给轴/姿态；晃瓶依次切6个实录端点，全100条核对通过。26为全50任务契约。

## 模型与训练队列

model_budget.json：初标Luna/high、失败选择Luna/medium、复查Terra/high、在线Terra/medium、恢复Terra/high两次、Sol6.1/high末次。服务器SDK不支持6.2 Sol，已改回6.1。原生图像块、精简工具返回、60秒等待减少额度。12月4日账号隔离已核，详情24。

before_sft_data.py等待采集完，标注原专家/自然成功/真实恢复，构建joint后一次SFT。检查expert-joint/BUILD_COMPLETE是否匹配新标签。尚无正式SFT或训后遵循结果。3200是计划回合，done.json是实际数。

两条真实恢复已完成标注与joint-execution-v2构建：锤子100024前缀186＋恢复925；滚筒100047前缀399＋恢复673。后者在闭合左手时原生成功，程序计划的lift没执行；首遍标注误写举起已通过实际tool spans纠正。data/recovery_execution.py给全部后续恢复请求加入执行计数/帧界；新CPU2项通过。原数据state/action哈希不变。网页/recovery/含13帧、程序、完整标签；源目录D/natural-recovery-examples-1205；小包199KB、本地E盘。不要用早期joint及初版两条标签。

## 发布

原大仓Yutenji-Nyamu/rlinf_fastwam三个分支：codex/visual-steering-sft-20261202、codex/rpent-visual-steering-20261202、codex/rpent-latest-visual-steering-20261202。只明列源码/轻量证据，最新核远端哈希见public/published-1205.json。完整回放、权重、认证和原始SDK会话不推。Windows根git忽略这些目录，clean不等于无改动。
