"""Draw completed FP32 GRPO outcomes and the paired evaluation bottleneck."""
import json,statistics,os
from datetime import datetime,timezone,timedelta
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
base=Path(__file__).resolve().parents[1] if os.name=='nt' else Path('/data/chenyiteng/deployment-20261202/visual-steering56/results')
data=json.loads((base/('private/precision-grpo-diagnostic-current-1204.out' if os.name=='nt' else 'grpo-curve-input-1204.json')).read_text(encoding='utf8'))
diag=json.loads((base/('public/grpo-diagnosis-1204.json' if os.name=='nt' else 'grpo-diagnosis-1204.json')).read_text(encoding='utf8'))
font=Path('C:/Windows/Fonts/msyh.ttc') if os.name=='nt' else base/'plot-font.ttc'
out=base/'public' if os.name=='nt' else base
if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
rows=data['rounds'];ev=list({r['round']:r for r in data['eval'] if r.get('n')==32}.values());ev.sort(key=lambda r:r['round'])
assert ev[0]['won']==18 and ev[-1]['won']==11
x=[r['round'] for r in rows];y=[100*r['won']/r['n'] for r in rows]
fig,axes=plt.subplots(2,1,figsize=(10,7.2),layout='constrained',gridspec_kw={'height_ratios':[1.2,1]})
ax=axes[0];ax.plot(x,y,color='#adc0d7',lw=1,label='训练每轮256局')
ax.plot(x[4:],[statistics.mean(y[i-4:i+1]) for i in range(4,len(y))],color='#3269a8',lw=2,label='训练5轮均值')
ax.plot([r['round'] for r in ev],[100*r['won']/32 for r in ev],color='#087c70',marker='o',lw=2,label='固定32局独评')
for r in ev:ax.annotate(f'{r["won"]}/32',(r['round'],100*r['won']/32),xytext=(0,9),textcoords='offset points',ha='center',fontsize=10)
ax.set(xlim=(0,48),ylim=(0,80),xlabel='完成轮次',ylabel='完整任务成功率（%）');ax.legend(frameon=False,loc='upper right');ax.grid(axis='y',alpha=.18)
ax=axes[1];a=diag['evaluations']['0'];z=diag['evaluations']['40'];labels=['到第1瓶','到第2瓶','到第3瓶','到第4瓶','完整成功']
for off,v,color,label in [(-.18,a,'#adc0d7','原始权重'),(.18,z,'#087c70','CP40')]:
 vals=v['reached']+[v['won']];bars=ax.bar([i+off for i in range(5)],vals,width=.34,color=color,label=label)
 ax.bar_label(bars,padding=3,fontsize=10)
ax.set(xticks=range(5),xticklabels=labels,ylim=(0,38),ylabel='固定32局中的局数');ax.legend(frameon=False,ncol=2,loc='upper right');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
fig.suptitle('GRPO 精度修复后：完整 CP47 · 已让卡给视觉任务\n退步集中在第3、4瓶，前两瓶仍能完成',fontsize=14)
fig.savefig(out/'grpo-current-1204.png',dpi=160);plt.close(fig)
(out/'grpo-current-1204.json').write_text(json.dumps(dict(completed=47,train=rows,eval=ev),ensure_ascii=False,indent=2),encoding='utf8')
print(str(out/'grpo-current-1204.png'))
