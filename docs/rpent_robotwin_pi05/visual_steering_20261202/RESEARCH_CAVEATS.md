# 研究边界与待核查项

## 12月3日阶段工具与恢复采集

- 当前B1按用户纠正采用agent注册的常驻函数：False时原VLA继续，trigger=True时才返回agent。函数在H50边界执行，不是动作块内部抢占；开夹爪事件表示反馈过阈值，不独立证明夹持对象已释放。45秒只在可选G.2示例代码中，主接口没有内置周期召回或VLM checker。
- RPent现有Toolkit提供独占工具调度、执行捕获和协作式取消，没有独立Python沙箱。注册代码在该工具进程中编译执行；当前复用此机制，尚未提供任意代码的进程隔离或函数内部抢占。Code-as-Monitor原文还有约束元素分割与CoTracker跟踪，本批首版只接机器人反馈和可选原始头图，不声称复现该感知栈。
- 原7项阶段/定位CPU检查已通过；新常驻monitor检查和真实触发须以各自新回执登记。保留的pi05_stage只用于旧行为兼容检查，已不注册为agent可调用工具。
- 已取得147动作原生成功的A2B回合是reference。后续从该回合持物状态主动开爪属于本项目受控扰动；RACER支持关键阶段动作扰动后采纠正数据，但未给出本项目这段固定开爪配方。必须从实际扰动后图像判定是否形成待恢复状态，扰动动作不能混作专家训练目标。
- 旧可运行RPent的per_step只有episode_status，return_all_frames只有head RGB；它不能直接用于本工具所需的逐步QPOS事件或完整三相机示教。旧链需要明确启用的逐步采集接点；新版相应捕获能力已有。当前尚未采得一条经过成功标注的恢复示教。
- 新版正常阶段嵌套调用沿外层ToolCallCapture记录，每个VLA块独立登记prediction；直接调用primitive而没有该上下文时不记录轨迹。其捕获器在整块RPC返回后写动作，异常chunk的已执行前缀可能缺失：上游`test_failed_chunk_discards_its_steps_but_keeps_prior_calls`明确覆盖“实际执行3步、只记录此前成功调用的1步”。恢复前缀不能由该异常回执补造；本轮旧链的逐动作落盘入口另行保留已执行记录。
- 原有50动作短测只证明策略执行与接口接通，native_success=false并不自动构成Agentic-Teacher意义上已经确认的完整失败回合。恢复数据需保存失败与介入依据；单纯从中间状态成功续接应按程序接管示教记载。
- 当前主训练已按用户最新范围收敛为视觉标记加完整文字的一个SFT分支；历史材料中的语言组、多对照与消融只代表此前规划。

## 12月2日推理复用中的源码路由修复

- 首次新slot RPC在环境导入阶段报 `No module named rlinf.envs.sim`。单独用原RPent解释器读取的RLinf位于原venv的site-packages，且目标 `envs/sim/robotwin/robotwin_env.py`确实存在，因此不是该环境缺包。
- 根代理沿daemon启动路径定位：`get_rlinf_repo_path()`默认选择RPent父目录下的`rlinf`；新部署目录恰好有同名SFT clone，其旧API源码被prepend给所有子进程，覆盖了原venv的环境实现。
- 修复在既有scope环境中显式设置 `RPENT_RLINF_ROOT=/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/lib/python3.11/site-packages`。策略仍由原 `--pi05-rlinf-repo` 选择Sidney工作树；没有替换RLinf环境、增加import fallback或修改仿真生命周期。实际闭环结果另以本轮RPC运行回执记录。

更新：2026-12-02。按用户偏好，局限、外推与待完成项集中存于此；当前执行状态以04总览和轻量回执为准。

## 推理证据

- 10 月 15 日单个 hammer 成功回合证明 agent → 工具 → π0.5 → 环境闭环；不能由此推得 agent 比纯 VLA 更好，也未量视觉标记服从率。旧 `pi05_act(prompt=...)` 明确未把该 prompt 传给策略，先前行为不能用来判定模型忽略指导。
- 原回合连续视频未保存，只有关键帧和动作日志。新对照所需逐帧观测—标记—动作数据需按新数据链收集。
- 本地历史启动脚本含旧模型名、代理、卡号和路径；当前复用必须按服务器实际配置。它不是直接复制执行的本轮启动命令。

## Sidney SFT 接线

1. **模板数据契约不同。** `robotwin_sft_openpi_pi05.yaml` 指定 `pi05_aloha_robotwin`，其数据配置默认 Aloha realignment 与 delta action。Sidney 必须用 `pi05_sidney_robotwin`，保持 `adapt_to_pi=False / extra_delta_transform=False / use_quantile_norm=False`。证据：[配置](../../../rlinf/models/embodiment/openpi/dataconfig/__init__.py)。
2. **原SFT统计路径会被新repo_id影响。** 通用`get_openpi_config()`在传入新数据`repo_id`时把`assets.asset_id`改为旧`config.data.repo_id`，与Sidney的`physical-intelligence/robotwin`资产名不同。本轮已显式指定原权重`openpi_data.norm_stats_path`，真实loader和两步训练沿用原mean/std。推理加载没有该repo_id覆盖。证据：[覆盖位置](../../../rlinf/models/embodiment/openpi/dataconfig/__init__.py)、[SFT调用](../../../rlinf/data/datasets/openpi_rlinf/official_sft_data_loader.py)。
3. 当前Sidney权重＋TCP标注样本已完成5/6卡两次真实SFT更新，CP2完整保存、813个tensor精确重载及namespace清理已通过，正式队列已启用。视觉标记＋完整文字的一次50k训练尚未开始；两步验收不提供长期训练或行为改善结论。
4. 本轮实际训练采用全参数配置，并在视觉、语言、action expert及其余参数四类取样中测得非零更新。该证据比单个冻结开关更具体；取样变化不表示逐个参数元素均已测到非零变化。[回执](../../../exports/visual-steering-1202/public/sft-acceptance.json)
5. LoRA 入口是现成代码能力；其实际目标模块覆盖、梯度和 checkpoint 导出须随选定配方核对。本轮没有把 LoRA 定成主方法，也没有实测显存/速度。
6. 当前已实跑的两卡配置为FULL_SHARD、每卡microbatch1、global16、FP32主参数/BF16计算，gradient checkpointing保持原关闭状态。它与通用模板的`no_shard / microbatch32 / global64 / 20k`不同；两步通过不代表正式50k全程资源表现已测完。
7. 当前 SFT worker 的通用 embodied validation 接口尚抛 NotImplementedError；本任务闭环评价应复用 RPent/RoboTwin rollout 入口，不直接调用该占位接口。
8. CP2的813个tensor已在实际加载路径逐项验证与full_weights精确一致；保真加载实现见训练README与08。回执中的“与原始基座权重差值”含初始化精度转换，因此真实训练更新证据仍取各步训练前后的参数probe。[精确重载回执](../../../exports/visual-steering-1202/public/checkpoint-reload.json)

## 数据与问题定义

- 给原 A 轨迹画 B 点仍保留 A 动作会制造错误监督。A/B 两种有效指令应分别对应正确动作；不应将未遵循的 rollout 当成该指导的正例。
- 自动标签若用未来夹爪位姿生成，应明确当前阶段的抓点/放点语义；部署时 agent 只能看当前观测。oracle 点测接收端、agent 点测全系统，两者分别报告。
- 图像坐标与缩放/裁剪同步处理；训练和推理使用相同标记生成逻辑。新的独立提示图像通道会改变输入合同，应留到需要它的后续分支。
- 源代码中的格式校验不等于研究任务的动作服从指标。主指标需直接统计目标 A/B 的选择与任务完成，单有语言解释合理或像素定位准确不能替代执行结果。

## 历史研究资料

- 旧视觉提示笔记用于定位 VP-VLA、MolmoAct、CrayonRobo 等路线；当前论文版本、原实验设置和仓库接口以本轮文献核查文件为准。不同架构的训练规模不可直接转成 π0.5 的双卡预算。
- GR00T 2 可作为数据构造与 agent/VLA 分工的主要参考；采用它的视觉标记思路不意味着更换成 GR00T 模型，也不意味着其完整训练投入能够照搬。


## 文献核查与迁移范围

- RPent的RoboTwin flywheel成绩是LingBot-VLA的50局任务内固定场景测试，不是本项目Sidney的成绩。本轮已完成Sidney接口与实际输入记录接线，真实Codex单次调用执行50动作后finish，native_success=false；该回执回答接线是否通，正式指令服从评价仍在A4。
- 已取得GR00T 2官方完整PDF并复读G.2 pp.102–107。G.2明确checkpoint mid-training、数据/优化/算力与对照，但没有逐模块列出本节冻结表；另一节few-shot的rank32 LoRA配方不能直接套成G.2更新范围。
- GR00T 2 的 WAM 架构、32/64×GB300、大规模 mid-training 与 π0.5 两卡适配不同。复制接口、标签生成和公平对照思路；训练规模须由本项目可用 SFT 栈确定。
- GR00T 2 的 LIBERO-PRO 仿真实验采用更丰富的彩色末端路径＋抓/放点接口，不能把其 69.6→85.0% 报成仅两个点的实验。真实机器人短程的 what/where 与 how 成绩分开；本次正文不跨组汇总。
- HINT的“无新增可训练参数”指接口不加新模块，不表示原策略冻结。其π0.5源码task配置沿默认nnx.Nothing过滤器、全部nnx.Param进入优化；本文已据08核对。独立Pattern Router的局部冻结描述不属于π0.5。
- Action-Sketcher 主实验用人工修订草图；自动生成版另有实验。不能把主结果称为完全自动标注；也不能仅凭摘要“reinforcement”字样就指定本项目用 RL。其第三阶段模块更新以附录表5与A.3明确表述为准。
- FineVLA 的 FG/Raw 数据集规模不同，重合轨迹的图像和动作一致；FG:Raw 是采样比，不是把全部轨迹一一配对后等量混合。本项目raw/marked是同轨迹的两份图像视图，正式SFT读取marked。
- VP-VLA 主输入保留原观察并另给视觉接口图，直接主RGB overlay是消融。不能把它写成对本项目单主相机覆盖实现的完全复现。坐标CE定位能力也不等同于行为服从。
- INSIGHT Bench 的对象现场指示符与 agent 在线覆盖标记是不同来源的视觉指令。可借其引导分类，首版成对目标切换以本项目设计和 GR00T 2 同场景成对协议为依据。
- 本轮已运行真实agent/冻结VLA单次调用、重标100局专家数据并完成两步GPU更新；尚未完成正式视觉SFT后的行为测试，不据接线或loss宣称视觉指令服从提升。

## 恢复数据与教师执行

- 2026-12-02 核验一手全文：Agentic-Teacher 2611.17394v1（11-12）、Recova 2610.01178v1（10-01）、RoboEvo² 2611.34675v1（11-25）、Boundary-Aware 2611.32238v1（11-24）。本文只提取方法；未运行其代码或复现结果。
- Agentic-Teacher 的 failure-driven post-training 不自动等同于每轮逐状态询问专家的经典 DAgger；主文用“可用于 DAgger 式迭代”表述本项目数据循环。其论文使用 π0，接本项目 π0.5 需继承自身动作格式/损失。其 flow-loss 筛选是数据兼容性启发式，不是成功概率或恢复因果归因。
- “因果帧”是 Agentic-Teacher 的诊断术语。agent 的视频诊断不构成经干预验证的因果解释；本项目用实际可重复恢复状态作为采集入口。
- 真实失败终态可能已经不可恢复；若使用更早的阶段入口，需把监督起点如实登记，不能称为从终态恢复。
- 本项目已有 RoboTwin 仿真，无需为第一版额外做 Recova 的 real-to-sim 重建。Recova 的双策略是它的设计；两卡第一版是否用单一条件化策略属于本项目提议。
- Teacher 若调用解析控制/规划器，其动作必须转换到与 π0.5 相同的执行表示并记录实际执行结果。只保存末端规划点、绘制标记或 agent 自称完成，都不足以提供所需动作监督。
- RoboEvo² CPD 需要同起点、匹配条件的成功/失败对；不匹配的成功恢复可用于 SFT，不能直接形成该偏好对。它的 PPO 是独立进一步训练，不能把全部数据回流称为 RL。
- 本轮 GR00T 2 公开页及白皮书检索支持 CaP recovery、visual steering 与 RL/self-imitation，尚未定位可准确引用的独立“GR00T 2 DAgger 配方”。检索出现的明确 DAgger 推荐来自 GR00T N1.6，不能混写版本。
- 本项目是否具备任意时刻完整物理状态恢复、可靠前缀重放、教师从失误状态续跑，仍须以现有沙箱接口为准。06 页为规划，不代表这些接口已验收。

## 本轮来源收敛与现场补充

- A2B左/右各50条是已验收短测数据。12月3日正式目标改为全部RoboTwin50任务统一增强、一次视觉＋细粒度语言SFT；优化仍用Sidney整套配方，当前接口统一G.2抓取圆点/释放十字，不加路径，具体覆盖见12。此前自定的双垫、200条新示教、5 epochs/batch32及单红十字不属于当前实施。
- “固定中性文字、只交换点”不是已核G.2/HINT的主协议；保留为本项目另议的诊断。G.2训练分支同数据/日程，推理使用同agent loop；不代表agent产生逐字相同文本。主规划的训练文本匹配与严格输入控制属于本工程复用原则后的实现。
- 原生A2B左/右的load_actors目标位置采样范围与退出条件不同；同seed不等于同初景。采用G.2严格成对协议需共享场景恢复与独立goal_side，尚未实现。±0.13m为原专家落点规则，并非本轮新增参数。
- 固定revision原包已恢复并读取相机标定、EEF及夹爪事件；100局TCP配对数据已生成，native/canonical状态对齐最大误差为0，真实loader与两步SFT已使用其样本。左右任务的存量示教仍不自动构成共同初景的反事实成对轨迹。
- HINT的公开训练为OpenPI JAX/NNX，现有主训练接口为RLinf/PyTorch；双卡和全参数更新的做法有来源，速度/显存不能直接当成本项目实测。HINT有extra_delta_transform，Sidney需absolute QPOS；其两套优化器weight decay分别1e-10和.01，不混拼。
- 当前HF模型卡的训练描述是发布方报告，不能当作本地Sidney原训练的独立复现记录。当前OpenPI README给full FT >70GB的硬件估计；也不是本项目数据/代码路径的显存测量。
- 原生任务play_once是固定阶段顺序，不是任意失败状态的恢复接口；旧Base_Task的plan_success=False会使后续专家函数返回，接管时需处理实际状态。代码老师必须采集实际QPOS动作；RPent新flywheel默认VLA段导出不自动覆盖几何教师段。
- Agentic-Teacher未逐项说明对象真值API、π0冻结/LoRA范围、原预训练数据混合比例、FM异常筛选阈值和重放状态误差容限；本项目不补造这些设定。它明确混合同批成功base rollout与修复局，不等于重混全部原预训练集。其OSC扰动不能直接套到QPOS弧度。
- 本轮分别以旧RPent 3d2d679和新版d712902为起点接入Sidney视觉指导，旧/新版CPU测试33/106项通过，并发布各自提交a7ff503e73a9/b5a9ab356a8c。真实agent单次接线回执与两条源码分支的CPU测试分别记账，不把后者当成两条分支均已完成整任务评估。

## 50任务配方与batch短测口径（2026-12-03晚）

- Motus的`num_train_steps=1000000`是公开配置上限，模型卡未给实际终止步数；Sidney/StarVLA的JSON或YAML未给完整设备拓扑，不由单个batch字段推断global。StarVLA clean2500与All27500是两个设置，All版YAML不冒充clean版实配。
- Openpi-PACE的逐任务训练条目不作为全50 joint依据；PixelCodePolicy的10k/batch32/96GB显卡属于真机基线训练段，不归到RoboTwin50。只报告作者明确的设置。
- 本次各batch只更新4次、去掉第1次计时；GPU活跃率按200ms采样匹配第2–4次更新。短窗口利用率不是FLOP利用率，也不是长程SFT收敛或全50数据loader性能；测试数据沿旧A2B100以便比较已有测量。
- 自然失败批次未来由实际推理提供；受控掉落样例只证明采集/动作监督入口。已有右侧标记未被遵循是一条真实指令失败实例，尚不能估计其频率。当前开爪监视不等于视觉错放检测。

## G.2 原图与阶段接口复读（2026-12-02）

- 已重新取得官方135页PDF并读取G.2 pp.102–107与Fig.8 p.12。Fig.8里的标记有黑色轮廓，但正文未说明这是实际输入渲染还是展示强调；不能从示意图反推其训练用精确半径、描边宽度或透明度。
- G.2的双点主线不编码末端姿态、接近方向或点间路径；p.107的时间着色路径是更早的单臂仿真接口，测试由仿真状态生成，不是论文已验证的在线agent路径规划协议。扩展成轨迹提示需另立对应训练输入与来源，不能标成双点主线的现成组件。
- 原pi05_act使用固定点并在指定H50块数后返回；12月3日常驻监视入口以run_monitored_policy取代agent逐块调用。pi05_stage保留历史CPU测试但不对agent注册。H50边界检查释放是适配现有动作合同的工程选择，不能称为复现原机器人连续事件时间精度。
- G.2未明确离散释放帧本帧的标记归属。我们release_frame是首个越过0.5开侧的样本；本项目已选择inclusive约定，把该帧视为被标注的释放动作端点，保持旧pair，后续帧才切下一pair或清点。此为本地离散约定；保留当前数据版本，不因这一帧重建100局。
- 当前A2B转换的100局均为单臂一对抓放（左臂42、右臂58），没有覆盖双臂交替或重叠持物。代码支持同臂顺序多对，但本批数据没有验证该分支。未来跨臂数据需要按两臂下一实际事件选动作臂，不能仅移除单臂检查后继续按grasp时间排序。
- 当前完成的是A2B抓放点重标与单次RPC接线；不是G.2完整agent loop的验收。释放/完成检查/45秒触发再规划及跨步骤换臂应按其各自实现和运行回执报告。未来范围不构成本轮数据的新门槛。
- 实际在线头图为320×240、训练头图为640×480。12月3日定案以640×480的r12/半长20/彩线宽7/黑边5缩放；320×240为6/10/4/3。取整仍有栅格差异，不能把PIL预览称为模型实际输入；严格展示调用运行时ResizeImages、Observation归一化及PyTorch模型预处理，保存实际224 tensor。尺寸与黑边按G.2 Fig.8展示图的实测可见性选择，不冒称作者训练参数；旧100局样式保留，新版本另存。

## RoboTwin50统一增强（2026-12-03）

- G.2 p107是单臂LIBERO仿真、几何真值生成的路径接口；扩展到RoboTwin双臂、agent在线画路径是本项目适配。共享renderer保证像素协议一致，不等于已经证明agent路径质量或50任务效果。
- 全50任务均能从原生TCP序列取路径，但位置路径不完整编码姿态/接触力。旋转、按压、铰接等保留具体语义、全四元数元数据和可选真实箭头/目标标注，不能把两端点当作任意操作的充分描述。
- HINT物理阶段来自真实人工标注；本项目`physical_phase=null`表示尚未标此类阶段。专家程序顺序与夹爪候选事件不能自动推出所有按压、交接或持续接触边界。
- 固定子任务路径、16个等时绘图点、双臂颜色渐变和描边是实现选择；同子任务不每帧缩短路径，以匹配在线常驻monitor前维持agent提示的协议。论文未规定本项目这些数值。
- 自动语言当前只为stack2/3建立源码顺序＋实录事件映射；泛化`task-specified object/destination`已撤销。A2B ep0具体对象语言来自实际图片、原文字及QPOS；其140/152右臂六关节完全相同，末段仅开爪，不能从裁剪图片误推上移。
- `pi0-aloha-clean50-v1`的adjust_bottle映射已通过episode0全部139帧原包state/next-action精确匹配，全量仍逐局核。50原包清单和可跑流水线不等于50任务细语言已经完成；正式完成标记只在50×50与全帧真实标签齐备后生成。两条联合样例使用独立目录和SAMPLE_COMPLETE。

## 12月3日实际诊断补充

- 固定原生`place_a2b_left/seed100000`、相同中性放置文字，只改变释放十字的诊断已执行：原始PNG、首RPC文字/state/双腕相同，标记头图改变880像素；两次均147动作并被原生left判成功，最终肥皂都在车左。这说明本对请求的右侧标记未被遵循，不把原生left成功当成right请求成功，也不以这一对请求代表全部50任务。
- 真正Codex已生成并注册monitor，一次策略工具调用146动作/3块、52.814秒，开爪触发才回来。早期仅固定脚本/CPU接口的记载属于此前状态；最新实例可由公开工具参数和源函数复核。它不是所有任务的通用完成监视器。
- micro8的4更新短测已选定正式packing；0.6403秒是排除首步后的同步optimizer更新均值，不含初始化/存盘/服务切换，不以此承诺正式50k总耗时。保持global16并不保证不同浮点归约顺序逐位一致。


## 12月3日点式主线收敛

- 先前path-v3及16点采样属于历史实现；当前renderer明确拒绝path schema，新样例、提示词和恢复sidecar统一gr00t2-points-v1。
- GR00T2点式语义不能自动覆盖按压/铰接/姿态控制。当前无真实抓放片段为空event_points；全50视觉语义仍待补，不能把可渲染或关键帧请求齐备表述成完成全50视觉标注。
- 全量prepare为2500局，其中101局有阶段标签，2399局待真实语义；当前没有批量Codex标注执行器。完整joint门槛不因源包齐备放宽。
- 原模型左右十字实验记录视觉未遵循的实际案例；本项目SFT未正式开始，尚无训练后效果结果。
- global16来自Sidney公开batch_size数值，本项目明确global口径；原发布JSON未提供启动GPU数/累积设置。micro8是固定global16下的吞吐选择，不代表完成global batch效果搜索。
