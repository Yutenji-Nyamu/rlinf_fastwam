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
cards=''.join(f'<div><strong>{value}</strong><span>{label}</span></div>' for label,value in [
 ('自然成功',c.get('natural_success',0)),('真实失败后恢复成功',c.get('recovered',0)),('当前列为真实失败',c.get('natural_failure',0)),('基础设施跳过',c.get('infrastructure_skipped',0))])
gpus='；'.join(f"{g['index']}卡 {g['used_mib']/1024:.1f} GiB，活跃率{g['utilization']}%" for g in s['gpus'])
server=s.get('server',{});disk=s['disks']
runtime=s.get('scheduler_runtime',{})
scheduler='跨任务共同队列已运行，空闲槽自动补下一回合。' if runtime.get('mode')=='global_natural_then_recovery' else '跨任务调度正在交接。'
page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>采集与GRPO</title>
<style>body{{font:17px/1.65 system-ui,"Microsoft Yahei";margin:0;background:#f4f6f8;color:#17232f}}main{{max-width:1150px;margin:auto;padding:24px}}h1{{font-size:27px}}h2{{font-size:21px}}a{{color:#185fa5}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.cards div,section{{padding:18px;background:white;border-radius:8px;margin:12px 0}}strong{{display:block;font-size:30px}}span{{font-size:15px}}img{{width:100%;height:auto}}.muted{{color:#536271}}@media(max-width:650px){{.cards{{grid-template-columns:1fr 1fr}}main{{padding:14px}}}}</style>
<main><a href="./?task=adjust_bottle">← 50任务轨迹与标注</a> · <a href="recovery/">两条真实失败恢复</a> · <a href="success/">三条新增自然成功</a><h1>采集状态与 GRPO 曲线</h1><p class="muted">现场快照：{html.escape(s['local_time'])}；页面不自动连接服务器。</p>
<div class="cards">{cards}</div><section><h2>当前执行</h2><p>50任务各64次自然推理，真实失败尝试恢复，成功也保留。自然16环境/卡，恢复最多10环境/卡。{scheduler}{gpus}。</p>
<p>已记录{s['collection']['total']}/3200回合；最近2小时{speed:.1f}回合/小时，剩余自然采集约{eta:.1f}小时，真实失败恢复另计。64指预定初始场景次数，成功、真实失败、基础设施错误分开统计。</p>
<p>/home余{disk['/home']['free_gib']:.0f} GiB；/data余{disk['/data']['free_gib']:.0f} GiB；/data2余{disk['/data2']['free_gib']/1024:.2f} TiB。整机可用内存{server.get('ram_available_gib','—')} GiB。新轨迹、joint和训练输出留Data2，网页图片留E盘，Home保留运行环境。</p>
<p>官方示教共2500条，当前复核通过{s['review'].get('current_render_reviewed',0)}条。<a href="https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/robotwin50-expert-visual-v0.1.1">下载专家数据</a>。新增数据已跑通3条自然成功、2条恢复成功的标注流程。当前真实失败中，{s['collection'].get('deferred_recovery',0)}条排队等恢复。</p><p>5/6卡依次做采集与恢复、从头做终点1/0 GRPO、一次B32视觉SFT、50任务前后评价。数据侧完成新增标注、交互看图与联合版发布后进入SFT。</p>
<details><summary>各任务采集进度（快照 {html.escape(p['local_time'])}）</summary><table style="width:100%;font-size:14px;text-align:left"><thead><tr><th>任务</th><th>记录数</th><th>自然成功</th><th>恢复成功</th><th>真实失败</th><th>设施跳过</th></tr></thead><tbody>{task_rows}</tbody></table></details></section>
<section><h2>GRPO：完整 CP47 已暂停</h2><p>固定独评从起点18/32降到CP40的11/32，退步集中在后两瓶。FP32解决小更新被舍入，但没有解决任务退步；目前重点怀疑阶段/用时奖励的归因和更新强度。</p>
<img src="grpo-current.png" alt="GRPO训练与固定独立评估曲线"><p>下一项已排队：原始权重重新开始，终点成功1/失败0，保留FP32、256/G8和原学习率；先不同时改512。</p></section>
<section><h2>数据怎么标</h2><p>每条轨迹一个模型回合，看关键帧、专家代码和动作事件；程序投影、画图并生成训练样本。当前聊天外层看实际标记图、改pipeline、重画再看。圆点=待操作部位，十字=当前到达/放置/作用目标；抓后／完成后清旧点。左洋红、右青。</p><p>已恢复常规额度：初标／失败定位Luna medium，指挥／复查／常规恢复Terra medium，最后一次困难恢复才Sol high。完整日志留服务器。</p></section></main></html>'''
(R/'status.html').write_text(page,encoding='utf8')
print(json.dumps(dict(status_url='http://127.0.0.1:9045/status.html',snapshot=s['local_time'])))
