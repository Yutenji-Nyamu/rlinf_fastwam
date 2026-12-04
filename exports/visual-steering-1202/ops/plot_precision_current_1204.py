"""Plot real fresh-run train/eval outcomes, preserving the fixed-32 protocol."""
import json,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56/results')
d=json.loads((b/'fp32-grpo-current-1204.json').read_text())
font_manager.fontManager.addfont(str(b/'plot-font.ttc'))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(b/'plot-font.ttc')).get_name(),'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
tr=d['train'];ev=d['eval'];x=[r['round'] for r in tr];y=[100*r['won']/r['n'] for r in tr]
fig,axes=plt.subplots(2,1,figsize=(10.5,7.8),layout='constrained')
ax=axes[0];ax.plot(x,y,color='#a9bed7',lw=1,label='训练每轮256局')
ax.plot(x[4:],[statistics.mean(y[i-4:i+1]) for i in range(4,len(y))],color='#2e61a7',lw=2,label='训练5轮均值')
ax.plot([r['round'] for r in ev],[100*r['won']/r['n'] for r in ev],color='#007b74',marker='o',lw=2.2,label='固定32局独评')
for r in ev:ax.annotate(f'{r["won"]}/32',(r['round'],100*r['won']/r['n']),xytext=(0,10),textcoords='offset points',ha='center',color='#005b56',fontsize=10)
ax.set(ylabel='完整成功率（%）',ylim=(0,100));ax.legend(loc='upper right',frameon=False,fontsize=10)
ax=axes[1];ax.plot(x,[r['mean_bottles'] for r in tr],color='#2e61a7',lw=1.4,label='训练')
ax.plot([r['round'] for r in ev],[r['mean_bottles'] for r in ev],color='#007b74',marker='o',lw=2.2,label='固定独评')
ax.set(ylabel='每局平均完成瓶数',ylim=(0,4));ax.legend(loc='lower right',frameon=False)
for ax in axes:ax.set(xlabel='完成轮次',xlim=(0,max(40,d['completed'])));ax.grid(axis='y',color='#dce1e8',lw=.6)
fig.suptitle(f'Dojo GRPO · FP32主参数从头重训\n完整 CP{d["completed"]} · {d["as_of"]} 北京时间',fontsize=15)
fig.savefig(b/'fp32-grpo-current-1204.png',dpi=150);plt.close(fig)
print(json.dumps({'completed':d['completed'],'eval':[{k:r[k] for k in ['round','n','won']} for r in ev]}))
