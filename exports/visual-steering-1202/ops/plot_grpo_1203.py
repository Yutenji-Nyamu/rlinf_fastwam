"""Render the existing training/evaluation definitions as a shareable CPU plot."""
import json,math,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

b=Path('/data/chenyiteng/deployment-20261202/visual-steering56/results')
d=json.loads((b/'grpo-curve-1203.json').read_text())
font_manager.fontManager.addfont(str(b/'plot-font.ttc'))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(b/'plot-font.ttc')).get_name(),
 'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
tr=d['train'];ev=d['eval'];xs=[v['round'] for v in tr];ys=[100*v['won']/256 for v in tr]
ma=[statistics.mean(ys[i-4:i+1]) for i in range(4,len(ys))]
fig,axes=plt.subplots(3,1,figsize=(12.6,11),layout='constrained')
ax=axes[0]
ax.plot(xs,ys,color='#9eb3c6',lw=1,label='逐轮训练 · 256局')
ax.plot(xs[4:],ma,color='#275fa3',lw=2,label='训练 · 5轮平均')
ax.plot([v['round'] for v in ev],[100*v['won']/32 for v in ev],color='#007b74',lw=2.5,marker='o',ms=4,label='固定布局独评 · 32局')
best=max(ev,key=lambda v:v['won']);last=ev[-1]
for v,offset in ((best,(8,12)),(last,(-62,14))):
 ax.annotate(f'CP{v["round"]}: {v["won"]}/32',(v['round'],100*v['won']/32),xytext=offset,textcoords='offset points',color='#005e58',fontsize=10)
ax.set(title='完整成功率',ylabel='成功率（%）',ylim=(0,100))
ax.legend(loc='lower right',ncol=3,frameon=False,fontsize=10)
ax=axes[1]
ax.plot(xs,[v['mean_bottles'] for v in tr],color='#275fa3',lw=1.5,label='训练')
ax.plot([v['round'] for v in ev],[v['mean_bottles'] for v in ev],color='#007b74',lw=2.5,marker='o',ms=4,label='固定独评')
ax.set(title='每局平均完成瓶数',ylabel='平均瓶数',ylim=(0,4))
ax.legend(loc='lower right',ncol=2,frameon=False)
ax=axes[2]
for key,scale,color,label in [('previous128',.5,'#b64b25','早期阶段奖励 · 128局/轮'),('previous256',1,'#275fa3','上一版阶段奖励 · 256局/轮'),('eval',1,'#007b74','当前阶段＋时间奖励 · 256局/轮')]:
 rows=d[key];ax.plot([v['round']*scale for v in rows],[100*v['won']/32 for v in rows],color=color,lw=2,marker='o',ms=3,label=label)
ax.set(title='历史版本固定独评 · 按累计采样量对齐',ylabel='成功率（%）',ylim=(0,100))
ax.legend(loc='lower right',ncol=1,frameon=False,fontsize=10)
for ax in axes:
 ax.grid(axis='y',color='#dce1de',lw=.6)
 ax.set_xlim(0,10*math.ceil(d['completed']/10));ax.set_xlabel('更新轮次（历史128局/轮折半）' if ax is axes[2] else '更新轮次')
fig.suptitle(f'Dojo π0.5 GRPO · 丢瓶子\n完整保存 CP{d["completed"]}/300 · {d["as_of"][:16].replace("T"," ")} 北京时间',fontsize=16)
fig.savefig(b/'grpo-curves-1203.png',dpi=150)
fig.canvas.draw()
box=axes[0].get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
box.y1=fig.get_figheight()
fig.savefig(b/'grpo-success-1203.png',dpi=150,bbox_inches=box.expanded(1.015,1.015))
plt.close(fig)
print(json.dumps({'png':str(b/'grpo-curves-1203.png'),'completed':d['completed']}))
