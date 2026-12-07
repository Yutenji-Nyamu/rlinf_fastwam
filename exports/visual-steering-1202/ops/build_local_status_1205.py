import html,json,shutil
from pathlib import Path
B=Path(__file__).resolve().parents[1];R=Path('E:/robotwin-review-20261204/site-v2')
s=json.loads((B/'public/current-delivery-1205.json').read_text(encoding='utf8'));c=s['collection']['statuses']
p=json.loads((B/'public/progress-generalization-1205.json').read_text(encoding='utf8'))
windows=p['windows'];speed=next(w['per_hour'] for w in windows if w['hours']==2)
remaining=3200-s['collection']['total'];eta=remaining/speed if speed else 0
titles={t['task']:t['title'] for t in json.loads((R/'catalog.json').read_text(encoding='utf8'))}
task_rows=''.join('<tr><td>'+html.escape(titles.get(t['task'],t['task']))+'</td><td>'+str(t['recorded'])+'/64</td>'+''.join('<td>'+str(t['outcomes'].get(k,0))+'</td>' for k in ['natural_success','recovered','natural_failure','infrastructure_skipped'])+'</tr>' for t in p['tasks'])
shutil.copy2(B/'public/grpo-current-1204.png',R/'grpo-current.png')
shutil.copy2(B/'public/natural-plate-1206.jpg',R/'natural-plate.jpg')
shutil.copy2(B/'public/natural-plate-left-1206.jpg',R/'natural-plate-left.jpg')
for task in ('bowls','blocks'):
    image=f'collected-three-{task}-1206.jpg'
    if (B/'public'/image).is_file():shutil.copy2(B/'public'/image,R/image)
cards=''.join(f'<div><strong>{value}</strong><span>{label}</span></div>' for label,value in [
 ('自然成功',c.get('natural_success',0)),('真实失败后恢复成功',c.get('recovered',0)),('初次失败，仍未救回',c.get('natural_failure',0)),('基础设施跳过',c.get('infrastructure_skipped',0))])
gpus='；'.join(f"{g['index']}卡 {g['used_mib']/1024:.1f} GiB，活跃率{g['utilization']}%" for g in s['gpus'])
server=s.get('server',{});disk=s['disks']
runtime=s.get('scheduler_runtime',{})
trial=s.get('recovery_capacity_trial',{})
capacity_text=f"恢复常规每卡 {s['plan']['recovery_envs_per_gpu']} 个环境"
if trial.get('active'):capacity_text+=f"，正在试每卡 {trial['per_gpu']} 个环境"
scheduler='跨任务共同队列已运行，空闲槽自动补下一回合。' if runtime.get('mode')=='global_natural_then_recovery' else '跨任务调度正在交接。'
batch=B/'public/random-collected-review-1206.json'
sample_rows=json.loads(batch.read_text(encoding='utf8')) if batch.is_file() else []
phase_text=(f'自然采集已完成 {s["collection"]["total"]}/3200，当前处理真实失败恢复。' if not remaining else f'已记录 {s["collection"]["total"]}/3200 回合。按最近两小时的速度，剩余自然采集约 {eta:.1f} 小时。')
two_hour=next((row for row in windows if row['hours']==2),{})
if not remaining and two_hour.get('recovery_cases_closed'):
    closed=two_hour['recovery_cases_closed']
    pending=s['collection'].get('deferred_recovery',0)
    phase_text+=(f" 最近两小时有 {closed} 个场景结束恢复，其中 {two_hour['recovery_cases_saved']} 个成功。"
                 f"按本时段速度，余下场景约需 {2*pending/closed:.0f} 小时，后续任务难度会影响时间。")
review_count=f'已复核展示 {sum(r["status"]=="natural_success" for r in sample_rows)} 条自然成功、{sum(r["status"]=="recovered" for r in sample_rows)} 条成功恢复。CPU 两路继续标注已完成的成功轨迹'
early=B/'public/ready-collected-labels-1206.json'
if early.is_file():
    proof=json.loads(early.read_bytes());ready=proof['labels_ready']
    review_count+=f'。展示批以外，{ready.get("natural_success",0)} 条自然成功和 {ready.get("recovered",0)} 条成功恢复已审完阶段与点，等待全量组包'
incident=B/'public/recovery-iteration-progress-1206.json'
recovery_note=''
if incident.is_file():
    update=json.loads(incident.read_bytes())
    limits=update['old_time_limit_across_tasks']
    checks=[]
    for row in update['matched']:
        stage='执行中' if row.get('native_success') is None else '原生成功' if row['native_success'] else '完成，原生未成功'
        method='重用原程序' if row['variant']=='split-budget' else '官方挂杯动作'
        checks.append(f"{row['seed']}（{method}）{stage}，已执行 {row.get('teacher_steps',0)} 个纠正动作")
    recovery_note=(f'<section><h2>挂杯恢复</h2><p>旧流程把重放、写代码和机器人动作共用 25 分钟。'
        f"有 {limits['affected_scenes']} 个场景、{limits['counts'].get('with_motion_near_old_wall_limit',0)} 次修复在机器人仍有动作时碰到旧时限。"
        f'现在执行中的程序有独立时间预算，挂杯教师可使用官方杯柄与挂钩的对齐姿态。</p><p>{"。".join(checks)}。</p>'
        '<a href="index.html?source=recovered&amp;task=hanging_mug#seed-100038">看挂杯的原前缀与成功恢复</a></section>')
stamp_receipt=B/'public/stamp-official-pregrasp-100049-1206.json'
if stamp_receipt.is_file():
    stamp=json.loads(stamp_receipt.read_bytes())
    result='仿真判定成功' if stamp['native_success'] else '仿真判定尚未达标'
    upstream_receipt=B/'public/stamp-upstream-pregrasp-40m-100049-1206.json'
    if not upstream_receipt.is_file():upstream_receipt=B/'public/stamp-upstream-pregrasp-100049-1206.json'
    upstream_text=''
    if upstream_receipt.is_file():
        latest=json.loads(upstream_receipt.read_bytes())
        if latest['native_success']:
            outcome='原生判定成功'
        elif latest.get('final_status') is None:
            outcome='录制结束时尚无终局判定'
        else:
            outcome='原生判定尚未达标'
        upstream_text=f' 同一介入点沿用上游 3 厘米设置后，记录了 {latest["corrective_actions"]} 个纠正动作，{outcome}。'
    native_path=B/'public/stamp-upstream-native-control-100049-1206.json'
    if native_path.is_file():
        tested=json.loads(native_path.read_bytes())['controls'][0]
        if tested.get('success'):
            dx,dy=tested['target_minus_seal_xy_mm']
            upstream_text+=f' 独立运行官方程序也从第 {tested["prefix"]} 步接手，3 厘米设置通过了仿真终局判定，印章与目标的横纵误差为 {dx:.1f}、{dy:.1f} 毫米。'
    recovery_note+=(f'<section><h2>同一条盖章失败，从哪里接手</h2><p>种子 100049 在第 399 步仍握着印章，但规划器无法从当时的握姿到达目标。'
        f'改从原轨迹第 {stamp["prefix"]} 步接手，使用安装版 10 厘米设置，记录 {stamp["corrective_actions"]} 个纠正动作，{result}。{upstream_text}以上复测均未调用模型写程序。</p></section>')
layer_path = B/'public/recovery-layer-audit-before.json'
pot_path = B/'public/lift-pot-100015-recorded-terminal.json'
if layer_path.is_file() and pot_path.is_file():
    audit = json.loads(layer_path.read_bytes())
    pot = json.loads(pot_path.read_bytes())
    route_text = []
    for key, label in [('official-task-code/code', '官方动作'), ('gpt-6.1-terra/medium', 'Terra 中档'), ('gpt-6.1-sol/medium', 'Sol 中档')]:
        outcomes = audit['by_route'][key]
        route_text.append(f'{label}救回 {outcomes.get("native_success", 0)}/{sum(outcomes.values())} 次')
    recovery_note = ('<section id="recovery-layers"><h2>这批失败是怎样救回的</h2>'
        f'<p>12 月 6 日 21:53–23:53，{"，".join(route_text)}。Sol 接手前两次处理后仍然失败的场景。分母是修复尝试次数，同一场景可尝试多次。</p>'
        f'<p>双耳锅在第 {pot["replayed_policy_actions"]} 步由右手补抓，执行 {pot["observed_corrections"]} 步后仿真判定成功。旧程序读取返回值时出错，漏记了这条轨迹。现已按原始动作还原，295 帧通过训练读取。</p>'
        '<a href="index.html?source=recovered&amp;task=lift_pot#seed-100015">看双耳锅从单手托住到双手抬起</a></section>') + recovery_note
page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>采集与GRPO</title>
<style>body{{font:17px/1.65 system-ui,"Microsoft Yahei";margin:0;background:#f4f6f8;color:#17232f}}main{{max-width:1150px;margin:auto;padding:24px}}h1{{font-size:27px}}h2{{font-size:21px}}a{{color:#185fa5}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.cards div,section{{padding:18px;background:white;border-radius:8px;margin:12px 0}}strong{{display:block;font-size:30px}}span{{font-size:15px}}img{{width:100%;height:auto}}.muted{{color:#536271}}@media(max-width:650px){{.cards{{grid-template-columns:1fr 1fr}}main{{padding:14px}}}}</style>
<main><a href="index.html">← 回到轨迹与标注</a><h1>采集状态与 GRPO 曲线</h1><p class="muted">现场快照 {html.escape(s['local_time'])}</p>
<div class="cards">{cards}</div><section><h2>当前执行</h2><p>50 个任务各 64 次自然推理。{capacity_text}。{scheduler}{gpus}。</p>
<p>{phase_text} 64 指每任务预定的初始场景次数。</p>
<p>/home余{disk['/home']['free_gib']:.0f} GiB；/data余{disk['/data']['free_gib']:.0f} GiB；/data2余{disk['/data2']['free_gib']/1024:.2f} TiB。整机可用内存{server.get('ram_available_gib','—')} GiB。新轨迹、joint和训练输出留Data2，网页图片留E盘，Home保留运行环境。</p>
<p>官方专家示教 {s['review'].get('current_render_reviewed',0)} 条全部公开，含三相机原图，共 22.17 GiB。<a href="https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Steering">下载完整专家集</a>。{review_count}。<a href="index.html?source=natural&amp;task=scan_object">看自然成功</a> · <a href="index.html?source=recovered&amp;task=blocks_ranking_size#seed-100062">看恢复成功</a> · <a href="blocks-ranking-size-100062-4x4.png">积木恢复 16 帧全图</a>。当前有 {s['collection'].get('deferred_recovery',0)} 条等待恢复或正在处理。</p><p>5、6 卡先采集与恢复，随后从头训练终点奖励 GRPO。专家示教和新增成功轨迹完成标注、复核与联合版发布后，用同一份数据做一次 B32 视觉语言 SFT，再评估 50 个任务。</p>
<details><summary>各任务采集进度（快照 {html.escape(p['local_time'])}）</summary><table style="width:100%;font-size:14px;text-align:left"><thead><tr><th>任务</th><th>记录数</th><th>自然成功</th><th>恢复成功</th><th>真实失败</th><th>设施跳过</th></tr></thead><tbody>{task_rows}</tbody></table></details></section>
{recovery_note}<section><h2>GRPO：完整 CP47 已暂停</h2><p>固定独评从起点18/32降到CP40的11/32，退步集中在后两瓶。FP32解决小更新被舍入，但没有解决任务退步；目前重点怀疑阶段/用时奖励的归因和更新强度。</p>
<img src="grpo-current.png" alt="GRPO训练与固定独立评估曲线"><p>下一项已排队：原始权重重新开始，终点成功1/失败0，保留FP32、256/G8和原学习率；先不同时改512。</p></section>
<section id="stack-review"><h2>新采复看 · 连续叠三件</h2>
<p>叠碗这一条，实际是右手、右手、左手依次抓碗。圆点随抓稳消失，十字从桌心切换到接收碗内，放妥后清空。</p>
<p><a href="collected-three-bowls-1206.jpg">叠三碗 · 19 帧并排</a>　<a href="collected-three-blocks-1206.jpg">叠三块 · 19 帧并排</a></p></section>
<section id="new-annotations"><h2>新采样本 · 白杯放绿盘</h2>
<p>种子 100028，共 140 帧。上排是原图，下排是训练输入。第 0–62 帧右手抓杯，第 63–136 帧搬到盘心，第 137–139 帧退手。</p>
<img src="natural-plate.jpg" alt="第0、63、137、139帧的原图和标记图，抓稳后只留盘心十字，放妥后清空">
<p>同任务换左手，种子 100005，共 127 帧。夹爪投影靠近左侧画面边缘，复核结合真实图像确定碗沿。两条轨迹共用盘心几何和画点程序。</p>
<img loading="lazy" src="natural-plate-left.jpg" alt="左手持蓝碗放上盘，四帧原图和训练输入">
<p>程序复用专家版的任务语义、坐标投影与绘图。新轨迹使用自己发出的指令和点作为候选，再看真实图像和夹爪事件确定每一段。原动作和左右腕图逐行一致。</p></section>
<section><h2>模型档位实测</h2><p>八局空杯任务中，Terra 低档与中档各成功 3/4。计入失败局，每条成功轨迹分别折合 2.09 和 1.95 标准 credits。在线指挥继续用中档。单臂放盘且有完整抓取事件及仿真盘心时，图像验点用 Luna 中档，和几何证据不符就交给 Terra。麦克风换手与盖章继续用 Terra 中档。</p></section></main></html>'''
freeze_file=B/'public/data-freeze-by-task-1207.json'
hold_file=B/'public/data-creation-hold-1207.json'
if freeze_file.exists() and hold_file.exists():
    frozen=json.loads(freeze_file.read_bytes());hold=json.loads(hold_file.read_bytes())
    ledger=''.join('<tr><td>'+html.escape(titles.get(t['task'],t['task']))+'</td><td>'+str(t['recorded'])+
        '</td>'+''.join('<td>'+str(t['outcomes'].get(k,0))+'</td>' for k in
        ('natural_success','recovered','natural_failure','infrastructure_skipped'))+'</tr>' for t in frozen['tasks'])
    release=B/'public/modelscope-recovery-publication-1207.json'
    published=('<a href="https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Recoveries">下载完整恢复集</a> · '
               if release.exists() else '')
    sec=(f'<section><h2>12 月 7 日已暂停造数</h2><p>50 个任务各 64 场，采集全部完成。服务器 Codex、失败恢复、自动标注已暂停。'
        f'最后核查 {html.escape(hold["local_time"])}。逐项目读取的新增额度记录为 {sum(hold["usage_events_after_hold"].values())}。</p>'
        '<p>1,103 条原始策略失败中，100 条恢复成功，覆盖 21 个任务、66,616 个实际动作。'
        '35 条有专家流程复核记录，65 条按实际执行记录补标。自然成功中 786 条已完成专家流程复核。</p>'
        '<p>'+published+'<a href="index.html?source=recovered&amp;task=blocks_ranking_size#seed-100062">看恢复轨迹</a> · '
        '<a href="blocks-ranking-size-100062-4x4.png">排积木 4 × 4 图</a> · '
        '<a href="https://www.modelscope.cn/datasets/yutenjiNyamu/RoboTwin50-Visual-Language-Steering">完整专家集</a></p>'
        f'<p>/home 可用 {hold["free_gib"]["/home"]:.0f} GiB，/data 可用 {hold["free_gib"]["/data"]:.0f} GiB，'
        f'/data2 可用 {hold["free_gib"]["/data2"]/1024:.2f} TiB。4 个已结束目录已迁入 Data2。</p>'
        '<details><summary>查看 50 个任务的场次数</summary><table><thead><tr><th>任务</th><th>初始场数</th>'
        '<th>自然成功</th><th>救回</th><th>仍失败</th><th>设施跳过</th></tr></thead><tbody>'+ledger+'</tbody></table></details></section>')
    opening,body=page.split('<section><h2>当前执行</h2>',1)
    page=opening+sec+body.split('</section>',1)[1]
    page=page.replace('下一项已排队：','封存前拟定的下一组设置为')
(R/'status.html').write_text(page,encoding='utf8')
print(json.dumps(dict(status_url='http://127.0.0.1:9045/status.html',snapshot=s['local_time'])))
