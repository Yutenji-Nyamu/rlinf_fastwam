# 内部接续 · 2026-12-05

**最新断点 · 12 月 7 日 11:01。** 造数、教师和标注已暂停。继续本专题先读[冻结库存](41_FREEZE_AND_DATA_INVENTORY.md)、[阶段选择](42_STAGE_AWARE_RECOVERY.md)和[恢复包及接续](43_RECOVERY_PACKAGE_AND_RESUME.md)。下文保留过去执行时的上下文。

用户明确授权后，优先复用现成的后台流程办完；只有确需本人操作时，才给一个已验证的入口和一句操作说明，避免重复确认、抢占桌面或让用户代办。

12 月 6 日的续接入口为[新采标注](31_PIPELINE_REVIEW_LOOP.md)、[额度试验](24_CODEX_QUOTA_AND_MODEL_CHOICES.md)和[专家发布说明](33_EXPERT_RELEASE_AND_QUEUE.md)。训练侧新增的 `recorded_policy_commands` 来自真实执行时的指令与点，保留起止帧和头图尺寸。恢复轨迹使用前缀与实际执行的工具区间。在深圳 1 机，运行中的自然采集使用标准 5、6 卡队列，临时在线试验按 `online_effort_trial.json` 的精确任务和种子取档，结果可用 `ops/online_effort_results.py` 更新。

## 当前路由

5/6 卡继续处理真实失败。离线教师可以用物体真值、功能点、指爪接触和原任务动作。挂杯、罐子、盖章、双耳锅均有原生成功。共用接口修正后，同一原程序可在原介入点重放。新的联合数据沿用专家标注工具，根据原动作和实际纠正段划分子任务。[程序接口和跨任务修正](40_RECOVERY_LAYERS_20261207.md) · [官方专家接手](39_RECOVERY_ITERATION_MUG.md) · [新采标注复核](37_COLLECTED_CONTACT_REVIEW.md)

<!-- collection-snapshot -->
2026-12-07 00:36:25（深圳 1 机）。3,200 次初始采集中有 1,912 条自然成功、1,103 条策略失败、185 次设施跳过。真实失败已救回 70 条，731 条排队或正在恢复。5、6 卡各 10 个常规恢复环境，Data2 余 5.94 TiB。两路 CPU 同时标注，展示批以外有 297 条自然成功和 14 条恢复成功已备好。本轮追回一条被旧接口漏计的双耳锅，并复用旧代码重放同类场景。[恢复率、模型和修复依据](40_RECOVERY_LAYERS_20261207.md) · [看双耳锅](http://127.0.0.1:9045/?source=recovered&task=lift_pot#seed-100015) · [队列与 GRPO 曲线](http://127.0.0.1:9045/status.html)
<!-- /collection-snapshot -->

新队列由 `ops/collection_first_queue.py` 等采集与延后恢复完成，再启动原 Dojo 权重的终点 GRPO。新增数据离线标注、交互审图并发布联合版。两个前置条件都满足后，从原 Sidney 做一次 B32 SFT。[专家版本与回执](33_EXPERT_RELEASE_AND_QUEUE.md)

## 19:43 历史快照

2026-12-05 19:43:48：已记录1107/3200；自然成功641，恢复成功33，真实失败335，基础设施跳过98。官方2500条初标齐，符合当前具体修订版本的复核2106/2500。 5/6卡仍自然16环境/卡。先读32新增问题与31流程；21为用户简洁交付。当前专项PID2568981（100条mic/block，2路medium），finisher已替换为2598491，等待原主队列3907101和专项结束，再处理未决与旧接触版本。原4099970已核无子进程后替换。新增自然成功3条在D/natural-success-examples-1205；瓶子边界已修，交接积木5段改6段后实际看f0/120/155/189，接收源点在呈现到位后才出现并落在暴露下段。新版success/共21帧已安装。后续换未展示样本继续复看，不把PREPARED当全量视觉验收。

新review_versions.py要求具体render版本，handover_contact_v3覆盖mic/block/bottles；相关旧v4要重新过默认腕图和串行拆段。原2500标签与前版本留存。新初标已删“保留持物旧圆点”提示；以后标注重用该入口。54条新的随机审图清单在public/fresh-visual-audit-1205.json。

全局颜色漏项教训已写AGENTS、PROJECT_CONTEXT和记忆ad-hoc note。展示仍localhost9045，原三条多帧、逐帧臂角色文字；success/新增成功，recovery/旧两条真实恢复。所有轻量源码/文档继续推原SFT分支，RPent推理本轮未改。

## 此前记录（旧时间与PID只供定位）


用户入口00，完整要求表21。最终回复直接给本地网页、现场数、解释与Git，不要求用户先读工程文档。

## 最新现场与额度（本轮结束前刷新）

2026-12-05 16:34:09：自然成功400条，真实失败后恢复成功33条；未恢复自然失败103条，基础设施跳过74条。 v4=319/2500。新协调器PID3019573已记录global_natural_then_recovery模式，跨任务逐例补位。

用户已撤回额外quota；所有子智能体已结束，Luna/Terra medium为常规档，Sol high只在第三次真实恢复。当前review pass8路，后续cap4；不重做已完成标签。新的reviewer同时看原图和实际overlay；已修pan三条、clock16、stapler23、cabinet32、switch24；150展示本次模型回执齐，全部2500仍须完成。最终网页/代码回执按21和public读取。全局队列切换后已新增真实成功：handover_mic seed100033，204动作，done时间1796459994；回执private/new-trial-result.out。

## 最新纠正优先读：目标语义 v4 正在修订

先读[29](29_TASK_GOAL_REVISION_1205.md)和已更新的[22](22_POINT_SEMANTICS_AND_REVIEW.md)。用户再次指出锤子／倒桶／锅的十字变成低层 TCP 目标，交接漏点、柜子残留、晃瓶边缘点近似不动。根因已核实：v3 要求保留 held source 与通用 lift TCP；事件扫描跨阶段；画外 source 被丢弃；晃瓶两组离屏 TCP 压到同一边缘。

代码修订与样例核验由根窗口推进。高层目标分别为方块作用面、大桶接收开口、锅内中心；source消费后清，完成／放置释放后清目标，画外源点不静默消失。锤子与两类交接的少量新版原尺寸图已看；不能扩写为全150、全2500或在线行为全部通过。最新要求见29，实时计数集中在21。

150展示样例第一轮134条模型reviewed、第二轮144/150；旧未决pan0、put_bottles三条、horizontal17/32继续验证。15:57实际再看新页又发现pan30/33、switch24、clock16、stapler23、cabinet32局部偏差，已反馈，144不能写成最终通过。当前r10已部署并通过63项：13+13+37，见`private/task-goal-deploy-r10.out`。首次pilot为6/8，旧7/8口径撤回。

新队列PID3907101，8workers、gpt-6.1-terra/high，顺序gallery两轮→全2500两轮；finisher PID4099970等待队列结束再处理剩余错误。新`RENDER_REVIEW=raw_and_stage_start_overlays_v1`将每阶段起始原图和实际overlay一起给模型，旧reviewed也重新过这一轮。`private/target-full-queue-launch-1205.out`与`target-errors-queued-1205.out`目前仍是旧PID回执，不能作当前证据，交付前需新回执。保留before标签，不让旧完成标志／旧joint触发SFT。

历史资源快照15:10:48：自然成功382、成功恢复33、未恢复自然失败89、基础设施74，合计578，覆盖11任务；旧v3 reviewed1307/error29。GPU5约51102MiB／100%，GPU6约57486MiB／100%，当时恢复每卡10环境；CPU128线程/load1约41.14，RAM可用1715.5GiB，data2余7294.6GiB、data余278.6GiB。此段仅留定位；最终交付先刷新现场，不把1307写成v4通过数。GRPO保存CP47，正式SFT未开始。

## 方向与入口

物理 5/6 卡先采集与恢复，再从原始 Dojo 权重启动 FP32、终点 1/0、256/G8 的新 GRPO。保留旧 CP47。数据侧新增轨迹沿用专家标注，交互检查后合成一份视觉＋细语言联合版 Release。新 GRPO 完成且联合版已发布，才从原始 Sidney π0.5 做一次 SFT（global32、micro16×2 卡、累计 1、50k），随后跑 50 任务前后评价。[当前入口](33_EXPERT_RELEASE_AND_QUEUE.md)

SZ1本人chenyiteng，固定host key。B=/data/chenyiteng/deployment-20261202/visual-steering56；D=/data2/chenyiteng/visual-steering-20261203/robotwin50。动态数运行ops/current_delivery_1205.py。

本地http://127.0.0.1:9045/；状态/曲线/status.html；图片E:/robotwin-review-20261204/site-v2。12-05 13:18快照150条经过旧v3目标复核，1748张WEBP约21MB；该版正是用户指出语义错误的版本，不能再称150条均正确。三轨迹/任务，多帧直接展开，禁止Sites和聊天内嵌。新图生成后核对页面快照与标签版本。

历史容量证据：14:03自然采集16+16环境约75.3/70.2GiB，14:10自然目录约345GiB。任务尾批和恢复阶段的实际环境数、显存会下降，不能将此容量证据写成每一刻的活跃数。

## 采集与修复

自然16环境/卡、恢复最多10/卡。按需加载原cuRobo使单环境6.4→4.1GiB；共享策略8548MiB。13:10实测16+16环境76077/75572MiB，84%/100%。旧评估每卡一个进程管理32环境，本方案每环境一个进程。lazy_curobo实测20动作状态差0、三初图MAE0、原规划器调用Success。

新调度问题：逐task屏障使任务尾批一张卡空等，显存低不全是并行数量设置。跨task全局自然采集→全局恢复已实现，4项调度CPU检查在服务器0.08秒通过；两phase不重叠，正准备当前wave健康排空后切换。**尚无实际切换回执，不能写成已有吞吐提升。** 最终交付需记录实际新owner/phase/并发与产出回执。

owner最初3711092；操作前重核UID/cmd。新增scene_points曾触发原Actor整数矩阵×浮点scale错误，部分回合0动作退出。已用浮点副本计算相同变换，CPU回归和真实handover_block一步记录均通过。

ops/requeue_scene_capture_failures_1205.py已完成排空并只归档该错误且0动作的43份done.json，由原owner补采；receipt状态handed_to_existing_owner。新16+16波次已执行新动作并新增自然成功，无停留的SIGSTOP协调器。

重复取图优化已通过：同20动作34.635→14.836秒，三图/状态/动作差均0；13:45已把RPENT_REUSE_CAPTURE_RGB默认设1，新环境生效，显式0可关闭。回执results/capture-rgb-reuse-1205.json。probe需独立子进程，单进程反复make_env会异常退出。16环境长任务墙钟改max(1200,3×原动作上限+300)秒，动作上限不变。

## 标注与几何

原2500初标齐。新队列按150展示样例两轮→全2500两轮运行，生成图复核不是只读raw/JSON；所有旧reviewed需匹配新的render_review字段才可复用。TARGET_REVIEW_COMPLETE必须匹配本轮语义版本、标签／renderer哈希，旧标志不能作为新全量证据。连接错误和语义问题分开处理，未决保留真实状态。root对实际新图提出的问题继续写回同条轨迹，不以reviewed字段替代审图。

模型选对象/手/阶段/语义；TCP和已有功能点由程序投影。旧H5无Actor位姿，但ZIP有seed.txt、_traj_data、scene_info。3个初景验证相机一致；药瓶垫、挂杯杆2条静态API目标已应用。移动锅不能套初始点。新增逐动作保存Actor位姿与功能点，转换至native sidecar，模型返回point_id+frame再投影；不进入agent观察。

固定大桶已有CPU几何：task_goal_geometry.py选真实mesh完整壁环中心＋最高桶口rim，固定scale和q变换，clean table_z_bias=0；world=[-0.45092041175812486,0.001995552192873673,0.7316246348567177]。倒桶与瓶子入桶按真实源码启用；后者直接传scene不受table_z_bias影响。几何4项检查已通过，不是倾倒／释放TCP、资产原点或模型猜图外像素；来源哈希按任务记录。瓶子入桶三条仍待新标签和图验证。

面包锅r10新增refine_receiver_stage.py：仅原专家place_bread_skillet，以scene_info动作臂、真实QPOS14串行命令和已核事件拆“仅锅臂调位／仅面包臂放入”混合段，不造坐标、不作用于recorded_npz恢复。全部50局dryrun回执`private/receiver-refinement-all50.out`为21 already_separated、29 split，无needs_review；这是分段检查而非50条新图通过。该任务render_review独加_receiver_v2，其他任务不变。

圆点为当前需要取得／接触的部位，执行后清除；在线闭爪只管理提示生命周期，不证明抓稳。十字为当前高层目标，释放后清除，抓前张开不能误清新阶段。左洋红右青粗黑边不变；可见物体优先选可见操作部位，真画外点保留原UV和方向。晃瓶100条已找到端点只证明提取；下一半程目标与文字正在修订，真正画外时方向提示不得冒充精确中心。01–50三组实图审查已齐；26已统一v4，最新实况以21为准。

## 模型与训练队列

model_budget.json：初标Luna/high、失败选择Luna/medium、复查Terra/high、在线Terra/medium、恢复Terra/high两次、Sol6.1/high末次。服务器SDK不支持6.2 Sol，已改回6.1。原生图像块、精简工具返回、60秒等待减少额度。12月4日账号隔离已核，详情24。

本轮集中修订获额外额度授权，当前复核用8路Terra/high；不把局部授权写成长期默认升档。模型选当前对象／手／语义，程序投影和绘制，模型实际看生成图并反馈，程序重建，人工样例再核，这个完整循环见31。

before_sft_data.py等待采集完，原专家／自然成功／真实恢复全部按通过核验的v4标签构建joint后才做一次SFT。检查expert-joint/BUILD_COMPLETE是否匹配新标签和renderer；旧版本完成文件不能放行。尚无正式SFT或训后遵循结果。3200是计划回合，done.json是实际数。

两条真实恢复已完成标注与joint-execution-v2构建：锤子100024前缀186＋恢复925；滚筒100047前缀399＋恢复673。后者在闭合左手时原生成功，程序计划的lift没执行；首遍标注误写举起已通过实际tool spans纠正。data/recovery_execution.py给全部后续恢复请求加入执行计数/帧界；新CPU2项通过。原数据state/action哈希不变。网页/recovery/含13帧、程序、完整标签；源目录D/natural-recovery-examples-1205；小包199KB、本地E盘。不要用早期joint及初版两条标签。

两条真实恢复已重标并构建`joint-task-goal-v4`共2183帧（锤子1111、滚筒1072），原SFT loader在CPU读取通过。state/action14逐值相同、双腕相同、逐帧细语言一致；只叠加头图标记／细语言，保留Sidney归一化。`private/v4-joint-build-check.out`含build一次、cuda空、data_only和ready_for_formal_training=false。滚筒源点[465,277]→[465,299]新图已实看落木杆；原TCP代理偏高，反馈后选真实物体部位。此为两条样例链完成，不是全量joint或正式SFT完成，勿再用旧joint-execution-v2。

## 发布

原大仓Yutenji-Nyamu/rlinf_fastwam三个分支：codex/visual-steering-sft-20261202、codex/rpent-visual-steering-20261202、codex/rpent-latest-visual-steering-20261202。只明列源码/轻量证据，最新核远端哈希见public/published-1205.json。完整回放、权重、认证和原始SDK会话不推。Windows根git忽略这些目录，clean不等于无改动。

本轮已核远端提交：`c394155e928741df2246ea4c6557f09b91691347`，分支`codex/visual-steering-sft-20261202`；42文件源码/文档/轻量证据。运行作业继续。
