# 研究边界与待核查项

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
3. 当前Sidney权重＋TCP标注样本已完成5/6卡两次真实SFT更新，CP2完整保存、813个tensor精确重载及namespace清理已通过，正式队列已启用。两组50k训练尚未开始；两步验收不提供长期训练或行为改善结论。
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
- FineVLA 的 FG/Raw 数据集规模不同，重合轨迹的图像和动作一致；FG:Raw 是采样比，不是把全部轨迹一一配对后等量混合。我们自行构造严格同轨迹对照。
- VP-VLA 主输入保留原观察并另给视觉接口图，直接主RGB overlay是消融。不能把它写成对本项目单主相机覆盖实现的完全复现。坐标CE定位能力也不等同于行为服从。
- INSIGHT Bench 的对象现场指示符与 agent 在线覆盖标记是不同来源的视觉指令。可借其引导分类，首版成对目标切换以本项目设计和 GR00T 2 同场景成对协议为依据。
- 本轮已运行真实agent/冻结VLA单次调用、重标100局专家数据并完成两步GPU更新；尚未完成语言/视觉正式训练后的行为对照，不据接线或loss宣称视觉指令服从提升。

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

- 当前主任务采用Action-Sketcher已有A2B左/右，数据来自服务器各50条存量；优化使用Sidney整套配方，主接口采用G.2双点与手臂颜色。此前自定的双垫、200条新示教、5 epochs/batch32及单红十字不属于当前实施。
- “固定中性文字、只交换点”不是已核G.2/HINT的主协议；保留为本项目另议的诊断。G.2训练分支同数据/日程，推理使用同agent loop；不代表agent产生逐字相同文本。主规划的训练文本匹配与严格输入控制属于本工程复用原则后的实现。
- 原生A2B左/右的load_actors目标位置采样范围与退出条件不同；同seed不等于同初景。采用G.2严格成对协议需共享场景恢复与独立goal_side，尚未实现。±0.13m为原专家落点规则，并非本轮新增参数。
- 固定revision原包已恢复并读取相机标定、EEF及夹爪事件；100局TCP配对数据已生成，native/canonical状态对齐最大误差为0，真实loader与两步SFT已使用其样本。左右任务的存量示教仍不自动构成共同初景的反事实成对轨迹。
- HINT的公开训练为OpenPI JAX/NNX，现有主训练接口为RLinf/PyTorch；双卡和全参数更新的做法有来源，速度/显存不能直接当成本项目实测。HINT有extra_delta_transform，Sidney需absolute QPOS；其两套优化器weight decay分别1e-10和.01，不混拼。
- 当前HF模型卡的训练描述是发布方报告，不能当作本地Sidney原训练的独立复现记录。当前OpenPI README给full FT >70GB的硬件估计；也不是本项目数据/代码路径的显存测量。
- 原生任务play_once是固定阶段顺序，不是任意失败状态的恢复接口；旧Base_Task的plan_success=False会使后续专家函数返回，接管时需处理实际状态。代码老师必须采集实际QPOS动作；RPent新flywheel默认VLA段导出不自动覆盖几何教师段。
- Agentic-Teacher未逐项说明对象真值API、π0冻结/LoRA范围、原预训练数据混合比例、FM异常筛选阈值和重放状态误差容限；本项目不补造这些设定。它明确混合同批成功base rollout与修复局，不等于重混全部原预训练集。其OSC扰动不能直接套到QPOS弧度。
- 本轮分别以旧RPent 3d2d679和新版d712902为起点接入Sidney视觉指导，旧/新版CPU测试33/106项通过，并发布各自提交a7ff503e73a9/b5a9ab356a8c。真实agent单次接线回执与两条源码分支的CPU测试分别记账，不把后者当成两条分支均已完成整任务评估。

## G.2 原图与阶段接口复读（2026-12-02）

- 已重新取得官方135页PDF并读取G.2 pp.102–107与Fig.8 p.12。Fig.8里的标记有黑色轮廓，但正文未说明这是实际输入渲染还是展示强调；不能从示意图反推其训练用精确半径、描边宽度或透明度。
- G.2的双点主线不编码末端姿态、接近方向或点间路径；p.107的时间着色路径是更早的单臂仿真接口，测试由仿真状态生成，不是论文已验证的在线agent路径规划协议。扩展成轨迹提示需另立对应训练输入与来源，不能标成双点主线的现成组件。
- 当前RPent一次pi05_act调用使用固定点并在指定H50块数后返回；尚未实现G.2释放/完成/45秒三类触发。H50边界检查释放是适配现有动作合同的工程选择，不能称为复现原机器人连续事件时间精度。
- G.2未明确离散释放帧本帧的标记归属。我们release_frame是首个越过0.5开侧的样本；本项目已选择inclusive约定，把该帧视为被标注的释放动作端点，保持旧pair，后续帧才切下一pair或清点。此为本地离散约定；保留当前数据版本，不因这一帧重建100局。
- 当前A2B转换的100局均为单臂一对抓放（左臂42、右臂58），没有覆盖双臂交替或重叠持物。代码支持同臂顺序多对，但本批数据没有验证该分支。未来跨臂数据需要按两臂下一实际事件选动作臂，不能仅移除单臂检查后继续按grasp时间排序。
- 当前完成的是A2B抓放点重标与单次RPC接线；不是G.2完整agent loop的验收。释放/完成检查/45秒触发再规划及跨步骤换臂应按其各自实现和运行回执报告。未来范围不构成本轮数据的新门槛。
- 实际在线头图为320×240、训练头图为640×480。默认标记现按640×480参照缩放，320×240的半径/半长/线宽为3/5/2；线宽1.5取整为2会保留栅格量化差异，不等于两幅模型预处理后图像逐像素相同。此为本工程统一尺寸的选择，G.2未给出精确像素尺寸。
