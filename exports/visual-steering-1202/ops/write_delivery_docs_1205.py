"""Keep a concise current index separate from the detailed engineering record."""
import json,re,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];B=ROOT/'exports/visual-steering-1202';D=ROOT/'docs/rpent_robotwin_pi05/visual_steering_20261202'
if (D/'33_EXPERT_RELEASE_AND_QUEUE.md').is_file():
 from refresh_expert_delivery_1205 import main
 main();raise SystemExit(0)
def write(path,text):path.write_text(text.strip()+'\n',encoding='utf8')
def archive(path):
 dest=D/'archive'/('20261205-before-'+path.name)
 if not dest.exists():shutil.copy2(path,dest)
status=json.loads((B/'public/current-delivery-1205.json').read_text(encoding='utf8'))
c=status['collection']['statuses'];r=status['review']['statuses'];stamp=status['local_time']
live=f"{stamp}：自然成功{c.get('natural_success',0)}、真实失败成功恢复{c.get('recovered',0)}、未恢复自然失败{c.get('natural_failure',0)}、基础设施跳过{c.get('infrastructure_skipped',0)}。原专家2500条初标齐；本轮目标复核{r.get('reviewed',0)}/2500。"
write(D/'00_INDEX.md',f'''# Agent＋VLA：当前入口

**一份视觉＋细语言数据，一次π0.5 SFT，覆盖RoboTwin50。** 5/6卡先做本主线；终点奖励GRPO排在SFT和50任务评价后。

[本地轨迹网页](http://127.0.0.1:9045/?task=adjust_bottle) · [两条真实失败恢复](http://127.0.0.1:9045/recovery/) · [采集状态与GRPO曲线](http://127.0.0.1:9045/status.html)。每任务3条不同质轨迹，多帧并排；全部图片在E盘，无需登录。

{live} 正式SFT未启动。自然采集16环境/卡、恢复最多10环境/卡；每卡一份常驻模型。

| 想了解什么 | 入口 |
|---|---|
| 本轮所有要求、已交付和还在跑的事 | [21 交付核对](21_DELIVERY_20261205.md) |
| 点标哪里、谁决定语义、谁计算坐标 | [22 标注与复核](22_POINT_SEMANTICS_AND_REVIEW.md) |
| agent、监视、成功/失败采集、恢复、一次训练 | [23 完整工作链](23_DATA_AGENT_COLLECTION_AND_TRAINING.md) |
| 额度、模型档位、真实工作过程 | [24 用量与选择](24_CODEX_QUOTA_AND_MODEL_CHOICES.md) |
| 别人已经发布哪些RoboTwin/RoboDojo标签 | [25 可用数据](25_RELEASED_ANNOTATED_DATA.md) |
| 每个任务的圆点和十字各指什么 | [26 全50任务语义表](26_TASK_POINT_CONTRACTS.md) |
| 为什么现在16环境、仿真API能提供哪些点 | [28 显存与几何实证](28_PARALLEL_MEMORY_AND_GEOMETRY.md) |
| 训练参数和多任务配方依据 | [09 训练与多任务](09_TRAINING_AND_MULTITASK.md) |
| GRPO退步线索与下一项终点奖励 | [19 GRPO诊断](19_GRPO_TERMINAL_REWARD_REVIEW.md) |

内部接续用[27](27_INTERNAL_HANDOFF_20261205.md)，不作为用户必读材料。原研究想法见[01](01_USER_IDEAS.md)，来源矩阵见[08](08_RECIPE_SOURCE_MATRIX.md)，历史原始输入输出见[11](11_INPUT_OUTPUT_EXAMPLES.md)。研究边界集中在RESEARCH_CAVEATS。
''')
write(D/'21_DELIVERY_20261205.md',f'''# 本轮要求与交付核对

现场：{live} 以本页和[小回执](../../../exports/visual-steering-1202/public/current-delivery-1205.json)为准，历史“已标完”只指初标完成。

| 本轮要求 | 已完成的工作 | 仍在执行 |
|---|---|---|
| 逐任务补齐标记，不只补截图 | 50任务×3条展示样例共150条完成本轮目标复查；独立检查两种晃瓶共100条，均找到6个实际往复端点 | 同一修订规则继续覆盖2500条 |
| 笔记本、微波炉、双臂呈现、麦克风/积木/瓶子交接 | 按实际阶段补空中终点，动作臂、持握和释放分别记录 | 全量逐轨迹复核 |
| 锤子/挂杯/盖章/扫码；盘垫篮秤架叠碗 | 操作对象圆点，实际作用/接收部位十字；不再统一把释放TCP当物体目的地 | 老数据表面点仍有看图定位的部分 |
| 风扇、篮子后续举起、柜子多手顺序 | 源码＋实际帧逐阶段核对；关闭抽屉把手不作为物体放点 | 同任务其他执行分支同步复核 |
| 画外目标与颜色 | 保留原UV，边缘十字配细语言说明方向；左洋红右青、粗黑边、无连线；训推同renderer | 训后评价这种提示是否被遵循 |
| 旋转、摇晃如何表示 | 点给位置，细语言给轴/方向/姿态；摇晃按实际端点顺序切下一十字 | 不增加另一训练组 |
| 标注是否只是模型猜点 | TCP点由程序投影；语义由源码＋多视图模型判定。已复现3个初景功能点，2条静态目标已替换为API坐标；新采集保留逐动作物体功能点 | 原专家移动物体的全程几何回放尚未接齐 |
| 页面少点击、少占C盘 | 本地HTML＋HTTP，50任务分页、3轨迹/任务、阶段帧直接展开；旧入口指向同一本地页；图片E盘 | 后续快照沿同入口刷新 |
| 并发一步估算、充分使用显存 | 去掉纯QPOS时预热双臂规划器；单环境6.4→4.1GiB；自然16/卡实测约74GiB，恢复10/卡。取图复用20动作34.6→14.8秒，图像/动作差0 | 继续累计完整回合吞吐 |
| 采集哪些数据、恢复怎样做 | 三路RGB/state/action、事件/标定、实际程序/回执；自然成功保留，真实失败重放前缀再修复；已有{c.get('recovered',0)}条成功恢复 | 50×64共3200回合长队列 |
| 一两条真实恢复展开看 | 锤子与滚筒各一条，实际前缀、程序、成功动作、细语言与标记同页展示；执行工具计数区分已执行动作和程序中未执行分支 | 其余恢复沿同一转换/标注链 |
| 额度、模型、档位与他人使用 | 五类环节统一配置；Luna做初标/定位，Terra做指挥/复查/常规恢复，Sol6.1做困难恢复；去重复图、base64文字和短轮询；隔离审计已有回执 | 按成功结果继续统计实际用量 |
| 公开现成数据 | 已查实际文件：ViGAR2500阶段、TACOR800阶段/点、RoboFailAtlas真实失败、MM-ACT子任务等 | 没有把它们直接当已匹配本动作接口的数据 |
| 一份SFT、B32、训练依据 | Sidney主干配方，B32在本机吞吐最高；语言/视觉增量同时写入joint；小样本更新/保存/重载已通 | 正式joint、SFT及50任务前后评价 |
| GRPO曲线、原因、下一项 | CP47保存；固定独评18/32→CP40的11/32。FP32已修，下一项只回到终点1/0，原256/G8等保留 | 排在视觉主线之后，未启动，不同时改512 |
| 多MD＋索引＋Git | 00为简洁索引，22–26/28为专题，27为内部接续；源码和轻量证据同步原大仓三个分支 | 发布哈希以public/published-1205.json为准 |

网页：[轨迹](http://127.0.0.1:9045/?task=adjust_bottle) · [真实恢复](http://127.0.0.1:9045/recovery/) · [状态/曲线](http://127.0.0.1:9045/status.html)。完整数据留服务器；图片缓存E盘。正式数据集Release在确认整包处理完成后发布。

不能混淆的三个阶段：已有可运行推理和训练链；本轮新增标注正在全量复核；正式SFT与训后遵循效果尚未完成。当前自然成功不能替代训后视觉遵循结果。
''')
archive(ROOT/'HANDOFF.md')
write(ROOT/'HANDOFF.md',f'''# 当前路由 · 2026-12-05

当前只走一条主干：Codex/RPent＋RoboTwin50＋Sidney多任务π0.5，一份细语言＋视觉joint，一次B32/50k SFT，随后50任务前后评价，再原始Dojo权重、FP32、终点1/0、256/G8 GRPO。旧完整CP47保留。

{live} 正式SFT未启动。物理5/6自然16环境/卡、恢复最多10/卡；lazy cuRobo已通过同种子三图像素一致/20动作状态差0/原规划器成功的验证。满载约74GiB/卡。

本地样例：http://127.0.0.1:9045/?task=adjust_bottle；状态/曲线：http://127.0.0.1:9045/status.html。图片E:/robotwin-review-20261204/site-v2；不内嵌聊天，不使用Sites。50×3轨迹各阶段并排。

先读[00简洁索引](docs/rpent_robotwin_pi05/visual_steering_20261202/00_INDEX.md)，内部接续读[27](docs/rpent_robotwin_pi05/visual_steering_20261202/27_INTERNAL_HANDOFF_20261205.md)。本轮全部要求见21，当前源码发布回执见exports/visual-steering-1202/public/published-1205.json。

SZ1 B=/data/chenyiteng/deployment-20261202/visual-steering56；D=/data2/chenyiteng/visual-steering-20261203/robotwin50。动态现场运行ops/current_delivery_1205.py；natural-rollouts逐局done.json是产出依据，target-review-1205是新目标复核依据。

接下来：维持当前采集/真实恢复和全量语义复核；留意端点、左右手和移动接收物；完成后沿原owner汇合joint并训练。不要把2500初标齐说成新复核已完成，不把计划3200说成已采完。所有新大临时产物放E盘；源码和轻量证据自行推既有大仓。
''')
p=ROOT/'PROJECT_CONTEXT.md';s=p.read_text(encoding='utf8');s=re.sub(r'当前视觉语言主线：[^\n]+',
 '当前视觉语言主线：一份细语言＋source圆/target十字joint，一次π0.5 SFT（global32、每卡16、累计1、50k），覆盖50任务。GPU5/6优先；自然16环境/卡、恢复最多10/卡，按需加载cuRobo。2500专家初标齐，新一轮目标复核及50×64自然/恢复采集继续；之后SFT和50任务评价，再终点1/0 GRPO。动态数见[HANDOFF](HANDOFF.md)，专题见[索引](docs/rpent_robotwin_pi05/visual_steering_20261202/00_INDEX.md)。',s,count=1);write(p,s)
for name in ['17_CURRENT_DELIVERY_20261204.md','20_LOCAL_GALLERY_AND_COLLECTION.md']:
 p=D/name;s=p.read_text(encoding='utf8');notice='> 这是12月4日的历史说明；当前入口、数量、模型和并发统一见[00](00_INDEX.md)与[21](21_DELIVERY_20261205.md)。\n\n'
 if not s.startswith(notice):write(p,notice+s)
for name in ['04_BASELINE_AND_ENGINEERING_TREE.md','16_PARALLEL_COLLECTION.md']:
 p=D/name;archive(p);s=p.read_text(encoding='utf8')
 notice='> 12月5日更新：当前完整链见[23](23_DATA_AGENT_COLLECTION_AND_TRAINING.md)，点语义见[22](22_POINT_SEMANTICS_AND_REVIEW.md)，实测并发见[28](28_PARALLEL_MEMORY_AND_GEOMETRY.md)，现场数量见[21](21_DELIVERY_20261205.md)。下文保留早期接线/测量过程，旧并发、旧模型和旧采集数量不作为当前状态。\n\n'
 if not s.startswith(notice):write(p,notice+s)
for name in ['robotwin-labels.html','robotwin-multi-episode-review.html']:
 write(B/'public'/name,'<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=http://127.0.0.1:9045/?task=adjust_bottle"><title>本地轨迹样例</title><p><a href="http://127.0.0.1:9045/?task=adjust_bottle">打开当前本地轨迹网页</a>：每条轨迹多帧并排，无需登录。</p></html>')
print(json.dumps(dict(time=stamp,documents=['00','21','HANDOFF','PROJECT_CONTEXT'],local_entry='http://127.0.0.1:9045/')))
