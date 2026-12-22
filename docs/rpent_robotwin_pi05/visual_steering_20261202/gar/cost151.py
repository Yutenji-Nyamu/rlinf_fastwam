"""Parse two rank-local checkpoint timings and the actual reported whole training steps."""
import re,json,ast
from pathlib import Path
import numpy as np
h=Path(__file__).resolve().parent
job=Path(json.loads((h.parent/'finished.json').read_bytes())['raw']).parents[2]/'gar149a-one'
raw=max(job.glob('launches/*/driver.log')).read_bytes()
pairs={}
for text in re.findall(rb'gar_checkpoint_timing (\{[^\n\r}]+\})',raw):
    a=ast.literal_eval(text.decode())
    pairs.setdefault(a['step'],{})[a['rank']]=a
dates={int(t):(float(a),float(b)) for t,a,b in re.findall(rb'\|\s*(\d+)/50000 \[[^\r\n]+?time/step=([.0-9e+-]+), time/training=([.0-9e+-]+)',raw)}
at=sorted(k for k in pairs if k>=1000 and k in dates and len(pairs[k])==2)
def stats(v):return np.percentile(v,[50,95]).round(5).tolist()
steady=[k for k in dates if k>500 and k<=at[-1]]
saves=[k for k in steady if k%500==0]
normal=[k for k in steady if k%500]
out=dict(steps=[501,at[-1]],measured=len(steady),normal=stats([dates[k][0]for k in normal]),
         training=stats([dates[k][1]for k in normal]),save_step=stats([dates[k][0]for k in saves]),
         total=sum(dates[k][0]for k in steady),paired=len(at))
for field in ['prepare','fsdp','pack_write','release_sync','publish_sync']:
    out[field]=[stats([pairs[k][rank][field]for k in at])for rank in (0,1)]
out['estimated_save_overhead']=round(sum(dates[k][0]-out['normal'][0]for k in saves),4)
out['tail_after_save']=stats([dates[k][0]for k in normal if k%500==1])
out['cache']=[]
for f in sorted(job.glob('train143-*.json')):
    a=json.loads(f.read_bytes())
    out['cache'].append([a['step'],a['cache']['warm_batches'],a['cache']['entries'],a['cache']['conflicts']])
out['rank0']=[[k,round(dates[k][0],4),*[round(pairs[k][0][f],4)for f in ('prepare','fsdp','pack_write','release_sync')]]for k in at]
print(out,flush=True)
(h/'cost151.json').write_text(json.dumps(out,indent=1))
