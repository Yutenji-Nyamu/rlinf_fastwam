"""Reuse the published Dojo curve definitions, adding only newly observed rounds."""
import argparse,json,math,statistics,sys
from datetime import datetime,timezone,timedelta
from pathlib import Path

root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'exports/dojo-stage-grpo-1129/baseline-review-1130/public'))
from dashboard import chart,TEAL,BLUE,ORANGE

p=argparse.ArgumentParser()
p.add_argument('snapshot',type=Path)
p.add_argument('previous',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
t=json.loads(a.snapshot.read_bytes());old=json.loads(a.previous.read_bytes());out=a.output
out.mkdir(parents=True,exist_ok=True)
cp=max(map(int,t['checkpoints']))
rounds={v['round']:v for v in old['train'] if v['round']<=cp}
rounds.update({v['round']:v for v in t['rounds'] if v['round']<=cp})
assert sorted(rounds)==list(range(1,cp+1))
ev=sorted((v for v in t['eval'] if 'won' in v and v['round']<=cp),key=lambda v:v['round'])
assert all(v['n']==32 for v in ev)
data={k:old[k] for k in ('previous256','previous128','historical') if k in old}
data.update(as_of=datetime.fromtimestamp(t['time'],timezone(timedelta(hours=8))).isoformat(timespec='minutes'),
 completed=cp,target=300,episodes_per_train_round=256,
 train=[{k:v[k] for k in ('round','won','mean_bottles')} for _,v in sorted(rounds.items())],
 eval=[{k:v[k] for k in ('round','won','n','official25','mean_bottles','paired_gain_loss','bottles_hist') if k in v} for v in ev],
 provenance=dict(source='native completed-waves, TensorBoard, complete checkpoint and handoff receipts',
 carried_published_rounds=[n for n in rounds if n not in {v['round'] for v in t['rounds']}]))
(out/'curve-data.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
tr=[(v['round'],v['won']/256*100) for v in data['train']]
avg=[(tr[i][0],statistics.mean(y for _,y in tr[i-4:i+1])) for i in range(4,len(tr))]
evaluation=[(v['round'],v['won']/32*100) for v in ev]
best=max(ev,key=lambda v:v['won']);last=ev[-1]
xmax=10*math.ceil(cp/10)
sections=[f'<p>更新时间 {data["as_of"]}；完整保存 {cp}/300。最新训练 {tr[-1][1]:.1f}%；最近5轮 {avg[-1][1]:.1f}%。固定独评：起点 {ev[0]["won"]}/32，最高 CP{best["round"]} {best["won"]}/32，最新 CP{last["round"]} {last["won"]}/32。</p>',
 '<h2>训练与固定布局独评</h2>',chart('完整成功率',[('训练 · 256局','#9eb3c6',tr,1.3,1.8),('训练 · 5轮平均',BLUE,avg,2.5,0),('固定布局独评 · 32局',TEAL,evaluation,3,4)],xmax=xmax),
 '<p>训练每轮256局并带探索；独评为固定32个布局。按原口径分开显示，横轴是真实更新轮次。</p>',
 '<h2>每局平均完成瓶数</h2>',chart('平均投进瓶数',[('训练',BLUE,[(v['round'],v['mean_bottles']) for v in data['train']],1.7,1),('独评',TEAL,[(v['round'],v['mean_bottles']) for v in ev],3,4)],xmax=xmax,ymax=4,yfmt='瓶'),
 '<h2>同任务历史版本，按累计采样量对齐</h2>',chart('固定独评成功率',[('当前 · 阶段加时间',TEAL,evaluation,3,4),('上一版 · 阶段奖励256',BLUE,[(v['round'],v['won']/32*100) for v in data['previous256']],2,3),('早期 · 阶段奖励128',ORANGE,[(v['round']/2,v['won']/32*100) for v in data['previous128']],2,3)],xmax=xmax),
 '<p>历史128局/轮的横坐标折半；每条线保留各自实测起点。</p>',
 '<h2>固定独评明细</h2><table><tr><th>轮次</th><th>完整成功/32</th><th>官方前25局</th><th>平均瓶数</th></tr>']
sections += [f'<tr><td>{v["round"]}</td><td>{v["won"]}/32</td><td>{v.get("official25")}/25</td><td>{v["mean_bottles"]:.3f}</td></tr>' for v in ev]
sections.append('</table>')
style='body{font:16px/1.6 "Microsoft YaHei",sans-serif;color:#172e27;background:#f4f7f5}main{max-width:1150px;margin:30px auto;padding:25px;background:white}h1{font-size:25px}h2{font-size:20px;margin-top:30px}.chart{width:100%;height:auto}.chart text{font:11px "Microsoft YaHei",sans-serif;fill:#344d45}.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:14px}.legend i{display:inline-block;width:18px;height:3px;margin-right:6px;vertical-align:middle}td,th{text-align:left;padding:5px 18px;border-bottom:1px solid #dbe2df}'
(out/'curves.html').write_text('<!doctype html><meta charset="utf-8"><title>GRPO曲线</title><style>'+style+'</style><main><h1>Dojo π0.5 GRPO · 丢瓶子</h1>'+''.join(sections)+'</main>',encoding='utf-8')
print(json.dumps(dict(completed=cp,latest_eval=last,best_eval=best,recent5_train_pct=avg[-1][1]),ensure_ascii=False))
