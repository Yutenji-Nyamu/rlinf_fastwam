"""Compare the exact first guide call across the 13 fixed-width drawer evaluations."""
from pathlib import Path
import hashlib,json
import numpy as np
from size_runtime import EVALUATION

B=Path(__file__).resolve().parents[1]
Q=B/'size-ranking-1207/cabinet-priority'
H=Q/'controlled-73'
def read(f):return json.loads(f.read_bytes())
def arm(name):return EVALUATION/f'cabinet-fixed73-{name}-cabinet-train-origin192-v1/formal/A'
def load(name,seed,signal):
    folder=arm(name)/f'seed-{seed}'
    calls=[json.loads(row) for row in (folder/'chunks.jsonl').read_bytes().splitlines()]
    c=next(row for row in calls if row['route'][0]==signal)
    with np.load(folder/f"input-{c['start']:04d}.npz")as f:
        imgs=hashlib.sha256(b''.join(f[x].tobytes() for x in ('model_head','wrists','state'))).hexdigest()
        data=f['actions'].astype(np.float64)
    assert data.shape==(50,14)
    return (c['start'],c['noise_seed'],c['instruction'],imgs),data,c['end']-c['start'],calls[-1]['end']

def diff(a,b):
    joints=[0,1,2,3,4,5,7,8,9,10,11,12]
    d=a-b
    return dict(arm_deg_rms=float(np.degrees(np.sqrt(np.mean(d[:,joints]**2)))),
                gripper_mae=float(np.abs(d[:,[6,13]]).mean()),same=bool(np.array_equal(a,b)))

def report():
    req={x['name']:x for x in read(H/'request.json')['rows']}
    complete=read(H/'complete.json')
    result={}
    for signal in ['regrasp','recenter']:
        names=sorted(k for k in complete if k.startswith(signal+'-'))
        cases=sorted(complete[names[0]]['triggered'])
        data={};info=[];wins={};prev=None
        for name in names:
            w=req[name]
            assert hashlib.sha256((Path(w['checkpoint'])/'size_prompt.pt').read_bytes()).hexdigest()==w['sha256']
            assert sorted(complete[name]['triggered'])==cases
            wins[name]=set(read(H/(name+'.json'))['wins'])
            data[name]={seed:load(name,seed,signal) for seed in cases}
        for name in names:
            w=req[name]
            v=dict(step=int(name.split('-')[1]),loss500=w['loss500'],sha256=w['sha256'],
                   success=len(wins[name]),triggered_wins=sorted(wins[name].intersection(cases)),
                   outcomes_changed_vs_final=sorted(wins[name]^wins[names[-1]]),episodes=[])
            for seed in cases:
                x,a,used,end=data[name][seed]
                ref,b,_,_=data[names[-1]][seed]
                assert x==ref,(name,seed,x[:2],ref[:2])
                item=dict(seed=seed,entry=x[0],executed=used,end=end,vs_final=diff(a,b))
                if prev:item['vs_previous']=diff(a,data[prev][seed][1])
                v['episodes'].append(item)
            v['median_vs_final']=float(np.median([e['vs_final']['arm_deg_rms']for e in v['episodes']]))
            info.append(v)
            prev=name
        assert len(set(v['sha256']for v in info))==len(info)
        result[signal]=info
    r=read(Q/'iteration75/placement75/route-only.json')
    old=set(read(H/'recenter-44500.json')['wins'])
    output=EVALUATION/'cabinet-placement75-route-only-44500-cabinet-train-origin192-v1/formal/A'
    cases=list(output.glob('seed-*/result.json'))
    assert len(cases)==192
    new={read(f)['seed']for f in cases if read(f)['native_success']}
    checks=[row for f in cases for row in read(f.parent/'slot-events.json').get('checks',[])]
    result['route_only']=dict(r,vs_original=dict(gained=sorted(new-old),lost=sorted(old-new)),preview_calls=len(checks),cached=sum(v['cached'] for v in checks))
    return result
if __name__=='__main__':
    data=report()
    (H/'stability77.json').write_text(json.dumps(data,indent=2))
    for signal in ['regrasp','recenter']:
        for row in data[signal]:print(signal,row['step'],round(row['loss500'],6),row['triggered_wins'],round(row['median_vs_final'],4))
    print(data['route_only'])
