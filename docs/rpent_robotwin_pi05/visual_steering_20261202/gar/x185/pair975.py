"""Check the two scans of seed 975 at the first differing values in each trace."""
import numpy as np
from pathlib import Path
import json
H=Path(__file__).resolve().parents[2]/'handoff182'
N=H/'native186'
Z=H/'x186'
def read(p):
    return json.loads(p.read_text())
p=N/'scores/4/5/975';q=Z/'turn186/check/4/5/975'
def diff():
 if not (q/'result.json').exists():return {}
 old,new=map(lambda p:read(p/'result.json'),(p,q))
 doc={'first_seed_equal':old['calls'][0]['decision']==new['calls'][0]['decision'],'same_text':old['text']==new['text'],'original':[old[k] for k in ('steps','success','stable')],'repeat':[new[k] for k in ('steps','success','stable')]}
 with np.load(p/'tape.npz') as a,np.load(q/'tape.npz') as b:
  for k in a.files:
   n=min(len(a[k]),len(b[k]))
   mx=np.abs(a[k][:n].astype('f8')-b[k][:n].astype('f8')).reshape(n,-1)
   different=np.where((mx>0).any(1))[0]
   z=int(different[0])if different.size else -1
   doc[k]=dict(first=z,first_max=float(mx[z].max()) if z>=0 else 0,first_values=int(np.count_nonzero(mx[z]))if z>=0 else 0)
 return doc
print(json.dumps(diff()))
