"""Update the concise entry and implementation tree from the final live receipt."""
import json
from pathlib import Path
R=Path(__file__).resolve().parents[3];B=R/'exports/visual-steering-1202';D=R/'docs/rpent_robotwin_pi05/visual_steering_20261202'
s=json.loads((B/'public/current-delivery-1205.json').read_text(encoding='utf8'))
c=s['collection']['statuses'];v=s['review']['statuses'];stamp=s['local_time']
live=f"{stamp}：自然成功{c.get('natural_success',0)}条，真实失败后恢复成功{c.get('recovered',0)}条；未恢复自然失败{c.get('natural_failure',0)}条，基础设施跳过{c.get('infrastructure_skipped',0)}条。"
runtime=s.get('scheduler_runtime',{});transition=s.get('scheduler_transition',{})
scheduler=(f"新协调器PID{runtime['pid']}已记录global_natural_then_recovery模式，跨任务逐例补位。" if runtime.get('mode')=='global_natural_then_recovery' else f"跨任务队列代码和4项CPU检查已完成；当前交接状态{transition.get('state','未读取')}，实际生效以runtime回执为准。")
gpu='；'.join(f"{g['index']}卡{g['used_mib']/1024:.1f} GiB／{g['utilization']}%" for g in s['gpus'])
def write(name,text):(D/name).write_text(text.strip()+'\n',encoding='utf8')
write('04_BASELINE_AND_ENGINEERING_TREE.md','''# Agent＋VLA：当前实现树

更新：2026-12-05。主干是现有Codex／RPent＋RoboTwin50＋Sidney多任务π0.5，一份同时增加视觉和细语言标签的数据，一次SFT。早期多组对照和旧并发留在archive，不再执行。

```text
现有多任务π0.5
├─ 推理：Codex看原图 → 当前细指令／动作臂／操作源／目标
│  └─ 统一画点 → VLA连续执行 → agent写的monitor触发 → 再看图更新
├─ 数据
│  ├─ 官方50任务×50条：原动作＋当前阶段细语言＋两类点
│  └─ 自然采集50×64次
│     ├─ 自然成功：保留实际轨迹
│     └─ 真实失败：前缀重放 → agent写修复程序 → 执行成功段
├─ 共用标注／复核
│  └─ 看原图与标记图 → 找问题 → 改阶段／几何／语义／生命周期 → 再画再看
├─ 合并一份joint → 一次B32 SFT → 50任务前后评价
└─ 此后：终点成功1／失败0 GRPO，保留FP32、256/G8及原学习率
```

圆点表示当前待操作的对象／接触部位；十字表示到达／放置／作用目标，不等于松手。左洋红右青，黑边、不加线。抓取后消去已消费圆点，完成后清目标；换手接收和真实再抓取建立新源。锤子指红块，面包指当时锅中心，倒桶指大桶口。旋转和次数由语言说明；摇晃使用下一半程目标，真正画外的点保留方向，不伪装成画内物体。

标注形态是共享程序＋少量任务适配＋逐轨迹模型回合。仿真和实际动作提供坐标候选，模型判断语义；缺物体功能点时，模型在真实参考图选择部位。没有为每个任务硬编码固定像素，也没有把任意TCP当作目标。详见[31实际流程](31_PIPELINE_REVIEW_LOOP.md)。

| 部分 | 主要依据／现有组件 | 当前状态 |
|---|---|---|
| agent与监视 | RPent工具执行框架；GR00T2附录G.2的多模态高层指挥；Code-as-Monitor | 原权重闭环和agent常驻monitor已通，按块清已完成点 |
| 视觉与语言 | GR00T2的点与细指令，MOKA的操作／功能点 | 50任务150条多样本实际审图；全2500新版复核继续 |
| 成功／恢复 | RoboTwin原专家；Agentic-Teacher真实失败前缀和程序修复 | 自然成功、真实恢复均留存；两条恢复2183帧已过原loader |
| SFT | Sidney原多任务配方，双卡实测B32吞吐最佳 | 一次joint SFT；正式训练尚未开始 |
| 定位与表达增强 | RPent grounding/SAM，HINT、VP-VLA、Action-Sketcher | 按真实定位错误接入；当前主干保持两类点与语言 |

细粒度依据、训练参数和对照取舍分别在[08](08_RECIPE_SOURCE_MATRIX.md)、[09](09_TRAINING_AND_MULTITASK.md)、[26](26_TASK_POINT_CONTRACTS.md)。当前现场与待办见[21](21_DELIVERY_20261205.md)，全部用户问题逐项见[14](14_REQUEST_AUDIT.md)。
''')
write('21_DELIVERY_20261205.md',f'''# 本轮交付与当前状态

{live} 本轮新版复核回执{v.get('reviewed',0)}/2500；原始2500条初标早已完成，两者分开计数。

[看50任务轨迹](http://127.0.0.1:9045/?task=place_bread_skillet) · [两条真实失败恢复](http://127.0.0.1:9045/recovery/) · [服务器与GRPO曲线](http://127.0.0.1:9045/status.html)。本地HTML，图片在E盘；每任务3条不同执行、多帧直接并排。

## 这次真正改了什么

- 50任务各3条已实际看图；针对新图再复核，修共享pipeline，保留task/episode/frame证据。不是只把网页上的点挪一下。
- 锤子目标改为红块；桶口使用已核固定几何；抓后源点和阶段完成后的旧目标清除。换手接收点、真实再抓取和提锅接触分别保留。
- 面包锅50条中29条旧阶段混合，按实际动作拆“定位锅／放面包”，其余21条保持。三条新版图已看到定位时无多余目标、放入时十字落当前锅中心、释放后清点。
- 闹钟按钮、订书机源、开关作用面和柜子把手的新图已复看修正。摇瓶使用下一半程目标和方向语言，不画当前TCP跟踪点。
- 真画外抓取和“对象可见但TCP投影越界”分开；滚筒30的画外源已重审。瓶子入桶30补看15张头／腕图，确认第138帧红标签可见，保留尝试抓取语义，不把闭爪当抓稳。
- 两条真实恢复已构建2183帧联合数据并通过原SFT loader：14维state/action、双腕不变，每帧细语言一致。63项相关服务器检查及4项调度检查通过。

## Codex和程序如何分工

一条轨迹一个模型标注／复核回合，看关键帧、专家代码、动作事件，需要时补帧；不是每帧调用模型。共享程序批量读数据、投影、画图和构建训练样本。当前聊天及子智能体看实际新图，发现共性错误就改pipeline，单例问题则补证据再修。初标100条stack2/3曾按已核专家顺序生成，本轮v4仍一并逐轨迹复核。具体过程、备份和版本在[31](31_PIPELINE_REVIEW_LOOP.md)。

## 服务器、额度和后续

现场：{gpu}；data2余{s['disks']['/data2']['free_gib']/1024:.2f} TiB。仅5/6卡用于本主线。自然16环境/卡、恢复最多10/卡；{scheduler} 当前wave健康回合没有被强杀。每卡显存约74–75 GiB的容量实测，与当前尾批实际占用分开记录。

用户已恢复常规额度：初标／失败定位Luna medium，复查／在线指挥／常规恢复Terra medium；前两次真实恢复失败后最后一次Sol high。三个子智能体已结束，新复查已实际使用medium；当前pass之后进程上限4路。已完成结果复用，完整账号重置后余额不从项目日志推算。[用量与配置](24_CODEX_QUOTA_AND_MODEL_CHOICES.md)。

顺序保持：完成官方新版复核和自然成功／恢复数据 → 一份视觉＋细语言joint → 一次B32 SFT → 50任务前后评价 → 终点奖励GRPO。正式SFT未启动，不能把自然成功当作训后标记遵循效果。GRPO停在完整CP47；固定独评18/32降至CP40的11/32，下一项从原权重、FP32、终点1/0、原256/G8起步，不同时改512。

代码与轻量证据同步既有大仓三个codex分支；完整轨迹留服务器。索引[00](00_INDEX.md)，实现树[04](04_BASELINE_AND_ENGINEERING_TREE.md)，全部多批问题核对[14](14_REQUEST_AUDIT.md)，原论文／数据依据[08](08_RECIPE_SOURCE_MATRIX.md)、[25](25_RELEASED_ANNOTATED_DATA.md)。各任务实际审图记录在audit_1205。
''')
p=D/'00_INDEX.md';text=p.read_text(encoding='utf8');start=text.index('\n\n',text.index('**当前先修数据语义'))+2;end=text.index('\n\n| 想了解什么',start)
text=text[:start]+f"{live} 新版逐条复核{v.get('reviewed',0)}/2500继续；150条展示已重新生成并审看重点修订。两条真实恢复2183帧通过原loader，正式SFT未开始。常规额度已恢复，详情见[21](21_DELIVERY_20261205.md)。"+text[end:];p.write_text(text,encoding='utf8')
p=D/'27_INTERNAL_HANDOFF_20261205.md';text=p.read_text(encoding='utf8');heading='## 最新现场与额度（本轮结束前刷新）\n\n'
if heading in text:
 start=text.index(heading);end=text.index('## 最新纠正优先读：目标语义',start);text=text[:start]+text[end:]
update=heading+live+f" v4={v.get('reviewed',0)}/2500。"+scheduler+"\n\n用户已撤回额外quota；所有子智能体已结束，Luna/Terra medium为常规档，Sol high只在第三次真实恢复。当前review pass8路，后续cap4；不重做已完成标签。新的reviewer同时看原图和实际overlay；已修pan三条、clock16、stapler23、cabinet32、switch24；150展示本次模型回执齐，全部2500仍须完成。最终网页/代码回执按21和public读取。\n\n"
text=text.replace('## 最新纠正优先读：目标语义',update+'## 最新纠正优先读：目标语义',1);p.write_text(text,encoding='utf8')
print(json.dumps(dict(snapshot=stamp,updated=['00','04','21','27'])))
