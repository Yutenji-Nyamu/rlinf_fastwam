"""Matched GAR trial summaries. No edits to the controller, trials or official score."""
from collections import defaultdict
from pathlib import Path
import json,os,sys
import numpy as np
from split182 import H,save,load,roster

def mid(xs):
    v=[x for x in xs if x is not None]
    return round(float(np.median(v)),3) if v else None

def approach(tcp,claw):
    # First closing approach. The first <0.5 command defines the event in every run.
    hits=np.flatnonzero(claw<.5)
    if not len(hits):return None
    end=int(hits[0])
    if end<1:return None
    far=np.flatnonzero(np.linalg.norm(tcp[:end+1]-tcp[end],axis=-1)>.04)
    return end-(int(far[-1])+1 if len(far) else 0)

def elevation(world,t):
    # Sustained height of the carried object, relative to the initial scene.
    objects=(0,1) if t==3 else (1,) if t==4 else (0,)
    if len(world)<11:return None
    values=world[:,objects,2]-world[0,objects,2]
    height=np.lib.stride_tricks.sliding_window_view(values,11,axis=0).min(-1).max(0)
    return [round(100.*float(y),4) for y in height]

def stats(path,t,channel,seed):
    r=load(path/'result.json')
    assert not r['errors'] and r['seed']==seed and r['channel']==channel
    with np.load(path/'tape.npz',allow_pickle=False)as f:
        state=f['states'];world=f['world'];actions=f['commands']
    n=len(actions)
    assert n==r['steps'] and len(state)==len(world)==n+1 and len(r['calls'])>0
    assert r['calls'][0]['start']==0 and r['calls'][-1]['end']==n and all(s['end']==u['start']for s,u in zip(r['calls'],r['calls'][1:]))
    assert all(np.isfinite(y).all()for y in (state,world,actions))
    close=[approach(state[:,26+7*j:29+7*j],actions[:,6+7*j])for j in range(2)]
    z=elevation(world,t)
    return dict(seed=seed,success=int(r['success']),steps=n,calls=len(r['calls']),near=close,
                height_cm=z,limit=int(r['limit']),source=r['scenes'],instruction=r['text'],
                pose=np.round(np.r_[state[0,:14],world[0].ravel()],6),hit_limit=n==r['limit'],
                segments=[e['end']-e['start']for e in r['calls']])

def twin(a,b):
    assert a['seed']==b['seed'] and a['instruction']==b['instruction'] and a['source']==b['source']
    assert a['limit']==b['limit'] and np.max(np.abs(a['pose']-b['pose']))<1e-4
    good=a['success']and b['success']
    pair=dict(seed=a['seed'],before=a['success'],after=b['success'])
    if good:
        near=[None if u is None or v is None else v-u for u,v in zip(a['near'],b['near'])]
        z=[v-u for u,v in zip(a['height_cm']or [],b['height_cm']or [])]
        pair.update(steps=b['steps']-a['steps'],calls=b['calls']-a['calls'],near=near,cm=mid(z))
    return pair
def collect(folder,key,probe):
    tasks=roster();stats_all=[];pairs=[];rows=[]
    for entry in tasks:
        t=entry['t'];task=folder/str(t)
        lookup={r['seed']:r['mark']for r in entry['items']}
        by=defaultdict(dict)
        for f in sorted(task.glob('[5-8]/*/result.json')):
            ch=int(f.parents[1].name);seed=int(f.parent.name)
            row=stats(f.parent,t,ch,seed);assert seed in lookup
            by[ch][seed]=row
        if not by:continue
        assert set(by) in ({5},{5,6,7,8})
        for ch,runs in sorted(by.items()):
            assert runs.keys()==by[5].keys() and (probe or runs.keys()==lookup.keys())
            wins=[x for x in runs.values()if x['success']]
            s=dict(step=key,t=t,style=ch,n=len(runs),won=len(wins),median_steps=mid(r['steps']for r in wins),
                   calls=sum(x['calls']for x in runs.values()),actions=sum(x['steps']for x in runs.values()),
                   misses=sorted(k for k,r in runs.items()if not r['success']))
            if ch!=5:
                matched=[dict(t=t,step=key,style=ch,mark=lookup[k],**twin(by[5][k],r))for k,r in runs.items()]
                both=[v for v in matched if v['before']and v['after']]
                pairs.extend(matched)
                s.update(common=len(both),faster=sum(r['steps']<0 for r in both),
                        slower=sum(r['steps']>0 for r in both),delta=mid(r['steps']for r in both),
                        higher=sum((r['cm']or 0)>0 for r in both),measured=sum(r['cm']is not None for r in both),
                        delta_cm=mid(r['cm']for r in both),
                        near=[mid(r['near'][j]for r in both)for j in (0,1)],
                        near_n=[sum(r['near'][j]is not None for r in both)for j in (0,1)],
                        gained=sum(v['after']and not v['before']for v in matched),
                        lost=sum(v['before']and not v['after']for v in matched))
            stats_all.append(s)
            rows.extend(dict(t=t,step=key,style=ch,mark=lookup[k],**{q:v for q,v in r.items()if q not in ('pose','instruction','source')})for k,r in runs.items())
    return dict(summary=stats_all,pairs=pairs,rollouts=rows)

def main(mode):
    root=H/mode/'scores'
    if mode=='probe':
        a=collect(H/'task-probe/lanes-4',90000,True)
        assert len(a['rollouts'])==40 and len(a['pairs'])==30
        save(H/'task-probe/pair-probe.json',a)
        print('dry',len(a['rollouts']),len(a['pairs']))
        return
    assert mode in ('joint','single')
    dirs=sorted(p for p in root.glob('[0-9]*')if p.is_dir())
    data=[collect(d,int(d.name),False)for d in dirs]
    output={k:sum((x[k]for x in data),[])for k in ('summary','pairs','rollouts')}
    assert len(output['rollouts'])==load(root/'done.json')['rollouts']==(5760 if mode=='joint'else 1152)
    save(root/'pairscore.json',output)
    for r in output['summary']:print(r['step'],r['t'],r['style'],r['won'],r['median_steps'],r.get('delta'))
if __name__=='__main__':main(sys.argv[1])
