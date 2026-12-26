"""Separate success, paired behavior and target response. Process only committed records."""
from pathlib import Path
from collections import Counter
import json,sys,statistics,os,time,hashlib
import numpy as np
A=Path(__file__).resolve().parent
W=A.parents[1]/'handoff182'
D=A.parent/'multi181'
read=lambda p:json.loads(p.read_bytes())
TASKS=read(D/'order.json')[:5]
def median(x):
    return round(float(statistics.median(x)),5)if len(x)else None

def approach(states,hand):
    """Duration inside the final six centimetres before the first closing per hand."""
    g=states[:,7*hand+6]
    closes=np.flatnonzero((g[:-1]>.5)&(g[1:]<=.5))+1
    if not len(closes):return None
    end=int(closes[0])
    # First 14 target joints and 12 real joints, then both 7D TCP poses.
    assert states.shape[1]==40
    origin=26+hand*7
    xyz=states[:end+1,origin:origin+3]
    outside=np.flatnonzero(np.linalg.norm(xyz-xyz[-1],axis=1)>.06)
    if not len(outside):return None
    return end-int(outside[-1])

def behavior(tape,t):
    """Sustained transport height. Exclude open-gripper samples and one-tick bounces."""
    j=int(t==4)
    with np.load(tape)as z:
        xyz=z['world'][:,j];states=z['states'];width=states[:,[6,13]]
        q=z['commands']
        assert len(xyz)==len(width)==len(q)+1
        z0=xyz[0,2]
        height=100*(xyz[1:,2]-z0)
        if t in (2,4):hand=int(xyz[0,0]>0)
        else:hand=0
        closed=width[1:,hand]<.2
        if t==1:closed|=width[1:,1]<.2
        opening=(width[1:,hand]>.8)
        if closed.any():
            last=int(np.flatnonzero(closed)[-1])
            event=np.flatnonzero(opening&(np.arange(len(height))>last))
        else:event=[]
        if len(height)<10:return None
        best=np.lib.stride_tricks.sliding_window_view(np.where(closed,height,-np.inf),10).min(1).max()
        return dict(held_cm=float(best)if np.isfinite(best)else None,opened=int(event[0]+1)if len(event)else None,
                    entry=[approach(states,h)for h in (0,1)])
def compare(root,t,ch,size):
    bank=read(D/'tasks'/TASKS[t]/'bank.json')
    ref=root/str(t)/'5';target=root/str(t)/str(ch)
    changed=[];diff=[];paired=Counter();tags=[];entry=[]
    for seed in bank['seeds'][:size]:
        d,e=ref/str(seed),target/str(seed)
        x,y=read(d/'result.json'),read(e/'result.json')
        assert x['text']==y['text']==bank['by_seed'][str(seed)]['text']
        assert x['seed']==y['seed']==seed and not x['errors']and not y['errors']
        assert x['scenes']==y['scenes']==bank['sha256']and x['checkpoint']==y['checkpoint']
        tags.append(seed)
        cell=({(True,True):'both',(False,False):'neither',(False,True):'extra',(True,False):'lost'})[x['success'],y['success']]
        paired[cell]+=1
        if cell=='both':
            changed.append(y['steps']-x['steps'])
            v,k=[behavior(f/'tape.npz',t)for f in (d,e)]
            if v and k:
                if ch==8 and v['held_cm'] is not None and k['held_cm'] is not None:
                    diff.append(k['held_cm']-v['held_cm'])
                obs=[b-a for a,b in zip(v['entry'],k['entry'])if a is not None and b is not None]
                if obs:entry.append(statistics.mean(obs))
    assert len(set(tags))==size
    return dict(paired=dict(paired),median_change=median(changed),faster=sum(d<0 for d in changed),
        approach_pairs=len(entry),median_approach=median(entry),longer_approach=sum(d>0 for d in entry),
        slower=sum(d>0 for d in changed),lift_pairs=len(diff),higher=sum(k>0 for k in diff),median_cm=median(diff))

def follow(rows):
    def by(items):
        z=[m['other_arm_gain']for m in items if m.get('other_arm_gain') is not None]
        return dict(n=len(items),correct_direction=sum(r['gain']>0 for r in items),
              response=median([r['gain']for r in items]),rest=median([r['outside']for r in items]),
              rmse=median([r['rmse_deg']for r in items]),scale={k:median([r['cfg_rmse'][k]for r in items])for k in ('0.0','1.0','1.25')},
              other_arm=median(z))
    result={'all':by(rows)}
    for label,key in [('task',lambda r:r['stage'].split('-')[0]),('distance',lambda r:str((r['slot']-1)//50)),
                      ('stage',lambda r:r['stage'])]:
        result[label]={k:by([r for r in rows if key(r)==k])for k in sorted(set(map(key,rows)))}
    return result

def collect(mode):
    root=W/mode
    dest=root/'scores';data=dict(name=mode,checkpoints={},follow={},rollouts=0)
    if mode=='probe':
        f=root/'follow/sample.json'
        return follow(read(f)['rows'])
    if mode=='task-probe':runs=[(dest.parent/'lanes-4',2)]
    else:runs=[(p,192)for p in sorted(dest.glob('*')) if p.name.isdigit()]
    for path,n in runs:
        task_list=[]
        for t in range(5):
            profile=path/str(t)/'profile.json'
            if not profile.is_file():continue
            r=read(profile)
            assert r['task']==t and r['total']==n*len(r['conditions'])
            for item in r['conditions']:
                assert item['n']==n
            r['pairs']={str(k):compare(path,t,k,n)for k in (6,7,8)}if len(r['conditions'])==4 else {}
            r['failed']={}
            for loc in sorted((path/str(t)).glob('*')):
                if not loc.name.isdigit():continue
                records=[read(p)for p in loc.glob('*/result.json')]
                assert len(records)==n
                r['failed'][loc.name]=sorted(f['seed']for f in records if not f['success'])
            task_list.append(r);data['rollouts']+=r['total']
        data['checkpoints'][path.name]=task_list
    for p in (root/'follow').glob('*.json'):
        if p.stem.isdigit():data['follow'][p.stem]=follow(read(p)['rows'])
    if (dest/'done.json').exists():assert read(dest/'done.json')['rollouts']==data['rollouts']
    return data
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('probe','task-probe','joint','single')
    data=collect(mode)
    output=W/mode/'progress182.json';temp=output.with_suffix('.tmp')
    temp.write_text(json.dumps(data,allow_nan=False));temp.replace(output)
    print(data['all']if mode=='probe'else (data['rollouts'],list(data['follow'])))
