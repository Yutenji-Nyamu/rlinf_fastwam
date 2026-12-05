"""Update the concise delivery and handoff from the current verified receipts."""
import json
from pathlib import Path
B=Path(__file__).resolve().parents[1];R=B.parents[1];D=R/'docs/rpent_robotwin_pi05/visual_steering_20261202'
if (D/'33_EXPERT_RELEASE_AND_QUEUE.md').is_file():
 from refresh_expert_delivery_1205 import main
 main();raise SystemExit(0)
s=json.loads((B/'public/current-delivery-1205.json').read_text(encoding='utf8'));p=json.loads((B/'public/progress-generalization-1205.json').read_text(encoding='utf8'))
c=s['collection']['statuses'];v=s['review']['current_render_reviewed'];speed=next(w['per_hour'] for w in p['windows'] if w['hours']==2)
eta=(3200-s['collection']['total'])/speed
brief=f"{s['local_time']}：已记录{s['collection']['total']}/3200；自然成功{c.get('natural_success',0)}，恢复成功{c.get('recovered',0)}，真实失败{c.get('natural_failure',0)}，基础设施跳过{c.get('infrastructure_skipped',0)}。官方2500条初标齐，符合当前具体修订版本的复核{v}/2500。"
gpu='；'.join(f"{g['index']}卡 {g['used_mib']/1024:.1f} GiB／{g['utilization']}%" for g in s['gpus'])
disk=s['disks']
archive=D/'archive/21_before_evening_1205.md'
if not archive.exists():archive.write_bytes((D/'21_DELIVERY_20261205.md').read_bytes())
text=f'''# 本轮交付与当前状态

{brief}

[本地50任务网页](http://127.0.0.1:9045/?task=handover_mic) · [新增自然成功样例](http://127.0.0.1:9045/success/) · [真实失败恢复](http://127.0.0.1:9045/recovery/) · [各任务进度、存储与GRPO曲线](http://127.0.0.1:9045/status.html)。图片留E盘，原入口直接多帧并排，无需登录。

## 这次修的是流程

- 排除原网页三条，另抽54条覆盖全部50任务实际看图；发现共性后回改入口，重新处理相关全量。[抽样与修法](32_RANDOM_REVIEW_AND_CONTACT_FIXES.md)。
- 麦克风边缘接手默认补双腕图，分清真实上段柄、供给夹指与画外接触。100条mic/block专项两路重审；瓶子交接沿全量重审。重点样例已重画复看。
- 对全部150条相关专家轨迹检查：35条积木、46条瓶子入桶有混合阶段，按真实串行命令拆“送到交接位/接收”。自然策略不套专家时间表，另据实际图像划分。
- 叠2/3块全部100条、250次抓取源点存在；原网页取中帧隐藏了已消费的抓点，现直接加每次获取的起始帧。扫码的抓枪、呈现盒子、扫描盒面分开表达。
- 找到初标提示残留“抓起后保留旧圆点”，已删改为当前语义；新成功瓶子的过早抓取完成边界已修。自然交接积木5段改6段后再次看图，f120只显示供给目标，f155/189接收圆落在实际暴露下段，抓后清点。
- 保留GR00T2左洋红/右青；增大图例、说明机器人本体左右、逐帧写左右臂与点角色。漏掉多轮颜色反馈的教训已写入项目及全局记忆。

## Codex具体参与多少

服务器对每条轨迹独立调用标注/复核模型，看关键帧、专家源码和实际事件，必要时补帧；决定阶段、细指令、动作臂、点的含义。程序负责读仿真几何/事件、投影、画图和逐帧数据构建；无合适几何点时模型选可见部位，不能都说成API自动标。当前聊天外层看真正生成的图，发现单例就补证据，发现共性就改共享代码再批处理。[完整流程和源码入口](31_PIPELINE_REVIEW_LOOP.md)。

原100条stack2/3初标曾按专家规则生成，本轮v4仍逐条复核；不是每帧模型调用，也不是50套固定坐标脚本。新采数据目前先跑通3条自然成功＋2条真实恢复样例；新采全量离线标注还在采集后的队列，不把成功回合数当标签完成数。

## 5/6卡、速度与存储

5/6卡继续自然采集，各16环境、每卡常驻模型、就绪观测合批，跨任务补位；全局自然阶段之后恢复最多10环境/卡。当前瞬时占用{gpu}。最近两小时{speed:.1f}回合/小时，剩余自然采集按该窗口约{eta:.1f}小时；长任务及真实恢复另计。每任务64是预定场景次数，成功/失败/设施错误分别保留；逐任务统计在本地status页。

/home余{disk['/home']['free_gib']:.0f} GiB，/data余{disk['/data']['free_gib']:.0f} GiB，/data2余{disk['/data2']['free_gib']/1024:.2f} TiB。新轨迹、联合数据和正式训练输出都安排在Data2；Home保留环境，网页缓存放E盘，不为本轮新增大拷贝到C盘。

用户已恢复常规额度：初标/失败定位Luna medium，复核/在线/普通恢复Terra medium，最后一次困难恢复才Sol high。复用已完成回执；专项与全量重试避免并发重复同一任务。[用量与配置](24_CODEX_QUOTA_AND_MODEL_CHOICES.md)。

## joint、一次SFT、50任务评价分别做什么

**joint是一份训练数据。** 每个样本同时有原任务＋当前细指令、画点头图、原双腕图/状态，以及真实动作。来源合并官方专家、新自然成功、真实失败后成功恢复段；不再拆语言组和视觉组。

**一次SFT训练一个π0.5。** 从原Sidney多任务权重开始，保持同一动作合同，学习这些视觉语言条件对应的动作。global batch32是每次参数更新的32个训练窗口；两卡各16、累计1，沿已测配置。它与采集每卡16个仿真环境是不同参数。50k更新、原优化配方暂保持，正式训练尚未开始。

**50任务评价看训练是否有用。** 原权重与这一个SFT权重用同一agent接口、同一组初景逐任务评成功率和目标遵循；输入由真实agent生成，不用专家未来点代替推理。不会增加此前已取消的语言SFT对照组。现有自然采集成功只能证明执行完成，尚不证明模型因标记而改变行为。

GRPO仍暂停在完整CP47；固定独评18/32降至CP40的11/32，当前曲线在status页。终点1/0重启已排在视觉SFT和50任务评价之后，保留FP32及256/G8，不同时改512。

## 仍在执行的部分

全2500条新版复核/剩余修订、50×64自然采集及真实失败恢复、这些新增轨迹的全量标注、完整joint、正式SFT和训练后50任务结果。当前已经交付的是共享代码修订、随机审图证据、更新网页和小样例链；各项状态不混计。全部多批要求入口见[14](14_REQUEST_AUDIT.md)，技术细项与论文依据见[08](08_RECIPE_SOURCE_MATRIX.md)、[09](09_TRAINING_AND_MULTITASK.md)、[32](32_RANDOM_REVIEW_AND_CONTACT_FIXES.md)。
'''
(D/'21_DELIVERY_20261205.md').write_text(text,encoding='utf8')
p27=D/'27_INTERNAL_HANDOFF_20261205.md';old=p27.read_text(encoding='utf8')
header=f'''# 内部接续 · 2026-12-05

## 晚间最新路由

{brief} 5/6卡仍自然16环境/卡。先读32新增问题与31流程；21为用户简洁交付。当前专项PID2568981（100条mic/block，2路medium），finisher已替换为2598491，等待原主队列3907101和专项结束，再处理未决与旧接触版本。原4099970已核无子进程后替换。新增自然成功3条在D/natural-success-examples-1205；瓶子边界已修，交接积木5段改6段后实际看f0/120/155/189，接收源点在呈现到位后才出现并落在暴露下段。新版success/共21帧已安装。后续换未展示样本继续复看，不把PREPARED当全量视觉验收。

新review_versions.py要求具体render版本，handover_contact_v3覆盖mic/block/bottles；相关旧v4要重新过默认腕图和串行拆段。原2500标签与前版本留存。新初标已删“保留持物旧圆点”提示；以后标注重用该入口。54条新的随机审图清单在public/fresh-visual-audit-1205.json。

全局颜色漏项教训已写AGENTS、PROJECT_CONTEXT和记忆ad-hoc note。展示仍localhost9045，原三条多帧、逐帧臂角色文字；success/新增成功，recovery/旧两条真实恢复。所有轻量源码/文档继续推原SFT分支，RPent推理本轮未改。

## 此前记录（旧时间与PID只供定位）
'''
if '## 此前记录（旧时间与PID只供定位）' in old:old=old.split('## 此前记录（旧时间与PID只供定位）',1)[1]
else:old=old.split('\n',1)[1]
p27.write_text(header+old,encoding='utf8')
(R/'HANDOFF.md').write_text(f'''# 当前交接

{brief}

5/6卡：视觉指令遵循主线，各16自然环境；跨任务全局自然→恢复。GRPO完整CP47暂停，终点1/0排在一次视觉语言SFT与50任务评价后。SFT尚未开始。

用户入口：http://127.0.0.1:9045/；新成功success/，恢复recovery/，状态与曲线status.html；全部图片在E:/robotwin-review-20261204/site-v2，不用Sites或聊天内嵌。

先读[00索引](docs/rpent_robotwin_pi05/visual_steering_20261202/00_INDEX.md)、[21简洁交付](docs/rpent_robotwin_pi05/visual_steering_20261202/21_DELIVERY_20261205.md)；实现接续读[32本轮随机审图与接手修复](docs/rpent_robotwin_pi05/visual_steering_20261202/32_RANDOM_REVIEW_AND_CONTACT_FIXES.md)和[27内部交接](docs/rpent_robotwin_pi05/visual_steering_20261202/27_INTERNAL_HANDOFF_20261205.md)。全部多批要求保留14。

SZ1 B=/data/chenyiteng/deployment-20261202/visual-steering56；D=/data2/chenyiteng/visual-steering-20261203/robotwin50。刷新用ops/current_delivery_1205.py和progress_generalization_1205.py。继续待完成标签、真实采集/恢复及新数据标注；共性修复覆盖相关全量，再换未展示样本看图。维持常规Luna/Terra medium，困难恢复最后一次Sol high。已有配色不等于用户可辨认，按实际页面完成交付。
''',encoding='utf8')
print(brief)
