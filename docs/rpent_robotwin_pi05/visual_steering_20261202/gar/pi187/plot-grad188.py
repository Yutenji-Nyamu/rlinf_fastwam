"""Render sparse measurements. Each column is one checkpoint, each cell shows three B64 batches."""
from pathlib import Path
import json
base=Path(__file__).resolve().parent
rows=json.loads((base/'gradients188.json').read_bytes())
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 996 540" width="996" height="540" role="img" aria-label="π187 梯度抽查">',
'<rect width="996" height="540" fill="#fbfcff"/><g font-family="Microsoft YaHei,Noto Sans CJK SC,sans-serif">']
def text(x,y,s,size=15,c='#243147',a='start'):
 out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{a}" fill="{c}">{s}</text>')
def line(x,y,x2,y2,c='#dce2e9',w=1):
 out.append(f'<path d="M{x} {y}L{x2} {y2}" stroke="{c}" stroke-width="{w}" fill="none"/>')
text(30,38,'π187  ·  共享参数上的辅助梯度有多大',23)
text(30,68,'同批动作梯度记作 100%。每栏是一次存档，圆点为三批中位数，竖线是最小到最大值。各行纵轴不同。',15)
for j,(tag,title,unit,c) in enumerate([('space','空间',300,'#145399'),('absolute','绝对末端',18,'#0c7669'),('relative','双手相对',1.5,'#8a511c')]):
 bottom=205+125*j
 v=lambda r:r['median'][tag][0]*100
 top=max(unit,max(100*z[tag][0]for r in rows for z in r['measurements'])*1.15)
 y=lambda f:bottom-100*f/top
 text(29,bottom-62,title,16,c)
 text(29,bottom-39,f'0–{top:.1f}%',13,'#617389')
 line(146,bottom,963,bottom)
 if j==0:
  line(146,y(100),963,y(100),'#8a9bab')
  text(145,y(100)+4,'动作 100%',12,'#617389','end')
 for i,r in enumerate(rows):
  x=round(172+i*770/max(1,len(rows)-1),1)
  vals=[100*z[tag][0]for z in r['measurements']]
  line(x,y(min(vals)),x,y(max(vals)),c,2)
  out.append(f'<circle cx="{x}" cy="{y(v(r))}" r="5" fill="{c}"/>')
  text(x,y(max(vals))-9,f'{v(r):.{0 if j==0 else j}f}%',11,c,'middle')
  if j==2:text(x,bottom+22+(i%2)*15,f"{r['step']/1000:g}k",11,'#344864','middle')
text(29,518,'横轴按观测次序等距排列。每次数据有变化，点之间未测。训练系数 0.30 / 0.15 / 0.015。',14,'#5f7288')
out.append('</g></svg>')
(base/'gradients188.svg').write_bytes(('\n'.join(out)+'\n').encode('utf8'))
