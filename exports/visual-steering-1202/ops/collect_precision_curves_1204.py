"""Plot the fresh run using actual completed waves and fixed evaluation receipts."""
import json,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

b=Path('/data/chenyiteng/deployment-20261202/visual-steering56/results')
run=Path.home()/'deployment-20261203/bottle-time256-fp32-56'
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(v) for v in p.read_text().splitlines()] if p.exists() else []
first=read(run/'first-update-verified.json')['complete']
resumed=read(run/'resume-verified.json')['complete']
initial=read(run/'initial-evaluation.json')
assert first['step']==1 and resumed['step']==2
train=[];lower=initial['time']
for cp in [first,resumed]:
    rows=[]
    for gpu in [5,6]:
        root=run/f'native-g{gpu}'
        timing=[w for w in lines(root/'timing.jsonl') if w.get('event')=='wave_complete' and
                w['mode']=='train' and lower<w['time']<=cp['time']]
        selected=timing[-2:];assert len(selected)==2
        waves={w['time']:w['rows'] for w in lines(root/'completed-waves.jsonl')}
        for w in selected:rows.extend(waves[w['time']])
    assert len(rows)==256
    train.append(dict(round=cp['step'],time=cp['time'],won=sum(bool(r['success']) for r in rows),
                      episodes=len(rows),mean_bottles=sum(r['bottles'] for r in rows)/len(rows)))
    lower=cp['time']
evaluation=[dict(round=0,won=initial['successes'],episodes=initial['episodes'],time=initial['time'])]
for record in lines(run/'evaluations.jsonl'):
    if record['round']==0 or record['time']<initial['time'] or record['round']>2:continue
    score=record['metrics']['eval/success_once']
    evaluation.append(dict(round=record['round'],won=round(score*32),episodes=32,time=record['time']))
assert any(r['round']==2 for r in evaluation)
data=dict(time=time.time(),experiment='bottle-time256-fp32-56',completed=2,train=train,eval=evaluation,
          unchanged_settings=dict(episodes_per_round=256,group_size=8,lr=5e-6,noise=0.5,reward='bottle_stage_time'),
          source='native completed-waves and formal evaluations.jsonl')
(b/'fp32-grpo-curves-1204.json').write_text(json.dumps(data,indent=2))
font_manager.fontManager.addfont(str(b/'plot-font.ttc'))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(b/'plot-font.ttc')).get_name(),
                     'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
for rows,color,label,marker in [(train,'#275fa3','训练 · 每轮256局','s'),(evaluation,'#007b74','固定独评 · 32局','o')]:
    ax.plot([r['round'] for r in rows],[100*r['won']/r['episodes'] for r in rows],
            color=color,marker=marker,lw=2,label=label)
    for r in rows:
        ax.annotate(f'{r["won"]}/{r["episodes"]}',(r['round'],100*r['won']/r['episodes']),
                    xytext=(0,9),textcoords='offset points',ha='center',color=color)
ax.set(title='Dojo GRPO · FP32主参数从头重训',xlabel='完成轮次',ylabel='成功率（%）',
       ylim=(0,100),xlim=(-.15,2.25),xticks=[0,1,2])
ax.grid(axis='y',color='#dce1de',lw=.6);ax.legend(loc='lower right',frameon=False)
fig.savefig(b/'fp32-grpo-curves-1204.png',dpi=150);plt.close(fig)
print(json.dumps(data))
