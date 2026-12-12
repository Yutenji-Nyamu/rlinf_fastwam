"""Compare the active prompt to the block raised at each first 25 mm threshold crossing."""
import numpy as np
import json
from pathlib import Path
from collections import Counter
def read(f):return json.loads(f.read_bytes())

def classify(s,a):
 rows=[]
 for f in sorted(s.glob("seed-*/result.json")):
  seed=int(f.parent.name[5:])
  assert (a/f.parent.name/'result.json').exists()
  win=read(f)["native_success"]
  other=read(a/f.parent.name/'result.json')["native_success"]
  seen=set()
  with np.load(f.parent/'scorer.npz')as z0:
   values=z0['step_xyz_tcp_grip_qpos'][:,1:10].reshape(-1,3,3)[:,:,2]
  h=values-values[0]
  calls=[json.loads(t)for t in (f.parent/'chunks.jsonl').read_text().splitlines()]
  off=[]
  for i,k in enumerate(("large","middle","small")):
   ii=np.flatnonzero(h[:,i]>.025)
   if not len(ii):continue
   seen.add(k)
   step=int(ii[0])+1
   route=next(c['route'][0]for c in calls if c['start']<step<=c['end'])
   if route!='subtask_'+k:off.append(k)
  deactivated=any(c['route']==['task']for c in calls)
  rows.append(dict(seed=seed,win=win,other=other,raised=len(seen),off=off,deactivated=deactivated))
 assert len(rows)==len({x['seed'] for x in rows})==192
 for r in rows:
  r['group']='partial' if r['raised']<3 else 'different_target' if r['off'] else 'all_on_target'
 return rows

if __name__=='__main__':
 from size_runtime import B,EVALUATION
 def path(name):return EVALUATION/(name+'-train-origin192-v1')/'formal/A'
 rows=classify(path("slot2-privileged-final"),path("prompt-task-256-cspd-adamw-step-50000"))
 print(Counter((x["win"],x["other"],x["group"])for x in rows))
 (B/"public/sorting-contact-1212.json").write_text(json.dumps(rows,indent=2))
