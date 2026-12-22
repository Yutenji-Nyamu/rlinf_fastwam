"""Use QCP Appendix A's arm-averaged EEF metric on successful 48k trajectories."""
from pathlib import Path
from collections import defaultdict
import numpy as np,json,itertools
H=Path(__file__).resolve().parent
S=H.parent/'one-selection143'
def read(p):return json.loads(p.read_bytes())
def score(s):
    p=np.stack((s['left_tcp_xyz'],s['right_tcp_xyz']),axis=1).astype('float64')
    v=np.diff(p,axis=0);step=np.linalg.norm(v,axis=-1).mean()
    jerk=np.linalg.norm(np.diff(v,axis=0),axis=-1).mean()/step
    return dict(n=len(p),step=step,length=step*(len(p)-1),eef=jerk)
rows=defaultdict(dict)
for entry in read(S/'candidates-all.json'):
    if entry['step']!=48000:continue
    d=S/'rollouts'/entry['label']/'formal/A'
    mode=entry['mode'].replace('guided-k','')
    for case in d.glob('seed-*'):
        seed=int(case.name[5:])
        if not read(case/'result.json')['native_success']:continue
        with np.load(case/'executed142.npz',allow_pickle=False) as data:rows[seed][mode]=score(data)
assert sum(map(len,rows.values()))==1085
def stat(rows):return np.percentile(rows,[10,25,50,75,90]).round(6).tolist()
auto=[row['0']for row in rows.values()if '0'in row]
pairs=[]
for seed,row in rows.items():
    suitable=[]
    for (i,a),(j,b)in itertools.combinations(row.items(),2):
        if abs(a['n']-b['n'])>2 or abs(a['length']-b['length'])>.05*min(a['length'],b['length']):continue
        suitable.append([round(max(a['eef'],b['eef'])/min(a['eef'],b['eef'])-1,6),i,j])
    if suitable:pairs.append([seed,*max(suitable)])
out=dict(success=sum(map(len,rows.values())),autonomous=len(auto),percentiles=[10,25,50,75,90],
         eef=stat([r['eef']for r in auto]),speed_mm=stat([1000*r['step']for r in auto]),
         matching=len(pairs),relative_spread=stat([x[1]for x in pairs]),
         over10pct=int(sum(x[1]>=.1 for x in pairs)),examples=sorted(pairs,key=lambda x:-x[1])[:10])
(H/'smooth151.json').write_text(json.dumps(out,indent=1));print(out)
