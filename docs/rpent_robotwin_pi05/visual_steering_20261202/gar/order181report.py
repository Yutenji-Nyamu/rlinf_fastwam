"""Validate physical outcomes separately from the video acquisition and model tests."""
from order181replay import D,read,save,cases
from order181select import check,C
from collections import defaultdict
import json,numpy as np
def results():
    trials=defaultdict(list)
    candidates=[];summary={}
    rows=list(cases());first=[]
    for i,(seed,*_) in enumerate(rows):
        for stage in ('GOLP','OGLP','GLOP','TOGETHER'):
            if i>=10 and stage=='TOGETHER':continue
            p=C/f'{seed}-{stage}.json'
            if not p.exists():continue
            r=read(p)
            prev=C/'attempts'/p.name
            initial=read(prev) if prev.exists() else r
            trials[stage].append(initial)
            if stage!='GOLP' and check(p):
                candidates.append(r)
            if not seed:
                with np.load(p.with_suffix('.npz'))as z:e=json.loads(str(z['events']))
                first.append({**r,'targets':{k:e[k][1]for k in ('front','close','lift','pull')}})
    for k,rr in trials.items():
        summary[k]=dict(total=len(rr),official=sum(r['success']for r in rr),settled=sum(r['stable']for r in rr),
                        steps={x:float(np.median([r[x] for r in rr]))for x in ('grip','pull','lift')})
    outcomes=[]
    for r in candidates:
        g,o,l=[r[k]for k in ('grip','pull','lift')]
        key=r['order'].split('_')[0]
        outcomes.append({'OGLP':o<g<l,'GLOP':g<l<o,'TOGETHER':g<o and abs(l-o)<=8}[key])
    extra=[]
    for p in sorted(C.glob('*_*.json')):
        r=read(p)
        if not r['seed']==97:continue
        with np.load(p.with_suffix('.npz'))as z:
            e=json.loads(str(z['events']))
            w=z['physical'];end=e['release'][0]-1
            extra.append(dict(order=r['order'],success=r['success'],settled=r['stable'],clearance_mm=round(float(w[end,0,2]-w[end,1,2])*1000,1),qualified=check(p)))
    result=dict(seeds=len(rows),baseline=summary,candidate_count=len(candidates),candidate_steps=sum(r['n'] for r in candidates),
               expected_order=sum(outcomes),example=first,repair97=extra,
               missing=[r for k,rr in trials.items() for r in rr if k!='GOLP' and not check(C/f"{r['seed']}-{k}.json")])
    save(D/'order181.json',result)
    print(json.dumps(result))
if __name__=='__main__':results()
