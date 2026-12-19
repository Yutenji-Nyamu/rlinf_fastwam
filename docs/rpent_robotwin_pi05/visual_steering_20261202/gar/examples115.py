import sys, io, json, base64
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
from PIL import Image
from label114 import identify, labels, draw_mask
root=Path(sys.argv[1])
groups=['cam_high','cam_left_wrist','cam_right_wrist']
out=[]
for i,start,title,desc in [(0,100,'魔方 · 右手握把','左手已经夹住魔方。右臂先对准把手，右爪再夹紧。'),(6,16,'手机 · 左手抓取','左手先到手机上方，再下探到抓点，最后闭爪。'),(2,151,'香皂 · 双臂接力','右手拉开抽屉，左手再抬起香皂。一段里可以给两侧手臂不同的目标。'),(0,220,'魔方 · 左手放置','左手把魔方送到抽屉内，随后松爪。')]:
 table=pq.read_table(root/f'data/chunk-000/episode_{i:06d}.parquet',columns=['action','observation.state']+['observation.images.'+g for g in groups],use_threads=False)
 cmd=np.vstack([table['observation.state'][0].as_py(), np.asarray(table['action'].to_pylist(),dtype=np.float32)]).astype(np.float32)
 ev=identify(cmd)
 data=[]
 for ch,group in enumerate(labels(ev)):
  for t,key in group:
   data.append([t,key,ch])
 masks=[draw_mask(ev,np.array([start]),k)[0] for k in range(5)]
 rows=[]
 for t,key,ch in sorted(data):
  if start<t<=start+50:
   sl=[slice(0,6),slice(7,13),slice(6,7),slice(13,14)][ch]
   rank=next(k for k,m in enumerate(masks) if m[t-start-1,sl].all())
   rows.append(dict(t=t,key=key,g=ch,num=rank,val=cmd[t,sl].tolist()))
 def img(c,t):
  r=table['observation.images.'+groups[c]][t].as_py()
  im=Image.open(io.BytesIO(r['bytes']) if r.get('bytes') else root/r['path']).convert('RGB')
  im.thumbnail((384,288),Image.Resampling.LANCZOS)
  buf=io.BytesIO()
  im.save(buf,'JPEG',quality=84,optimize=True)
  return base64.b64encode(buf.getvalue()).decode()
 out.append(dict(i=i,s=start,n=len(cmd)-1,title=title,desc=desc,ev=sorted(data),rows=rows,images=[img(c,start) for c in range(3)],examples=[img(0,r['t']) for r in rows],sizes=[int(m.sum())for m in masks]))
print(json.dumps(out,ensure_ascii=False))
