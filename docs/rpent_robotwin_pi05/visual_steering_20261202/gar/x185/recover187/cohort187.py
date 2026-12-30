"""Same seeds and failure taxonomy as the archived 186 native run. New outcome is reactive X-GAR 50k."""
from pathlib import Path
import sys,os,json
R=Path(__file__).resolve().parent
M=R.parent
G=M.parent
B=G.parents[2]
H=G/'handoff182'
D=H/'recover187'
F=H/'poolplus186/full/x186/eval/step-050000/scores'
sys.path[:0]=[str(M/'x186'),str(M/'recovery185'),str(B/'ops')]
from semantic186 import read,save,digest
from collections import Counter

def path(t,s):return F/'reactive'/str(t)/'5'/str(s)
def key(t,s):return f'react187-{t}-{s}'
def audit():
    import failuremap186 as a
    import numpy as np
    old={(x['t'],x['seed']):x for x in read(H/'xremedy186/failuremap186.json')['rows']}
    rows=[]
    for t in range(5):
        src=read(F/f'core-{t}.json')
        for rec in src['rows']:
            s=rec['seed']
            detail,w,st=a.tape(path(t,s),src['task'],s)
            assert detail['reactive'] and detail['complete'] and detail['success']==rec['reactive']
            info,stage=a.diagnose(t,w,st)
            h=old[t,s]
            assert h['x']==rec['native']
            rr=dict(**rec,t=t,stage=stage,stable=detail['stable'] and detail['success'],old_stage=h['stage'],
                    steps=detail['steps'],pi=h['react180'],**info)
            rr['end_mm']=[round(float(x*1000),2)for x in w[-1,:,2]-w[0,:,2]]
            if t==2:
                rr['end_dist_mm']=round(float(abs(w[-1,0]-w[-1,1]).sum()*1000),1)
            rows.append(rr)
    failures=[r for r in rows if not r['reactive']]
    assert len(rows)==240 and len(failures)==56
    summary=[]
    for t in range(5):
        sr=[r for r in rows if r['t']==t]
        fs=[r for r in sr if not r['reactive']]
        flags={}
        for name in sorted(set(k for r in sr for k in r['flags'])):
            flags[name]=[sum(name in r['flags'] for r in sr if r['reactive']==flag)for flag in (False,True)]
        summary.append(dict(failed=len(fs),clusters=Counter(r['stage']for r in fs),flags=flags,
           old_failed=sum(not r['native']for r in fs),pi_pass=sum(r['pi']for r in fs),unstable=sum(r['reactive']and not r['stable']for r in sr)))
    save(D/'cohort.json',dict(rows=rows,summary=summary))
    print(summary)
if __name__=='__main__':audit()
