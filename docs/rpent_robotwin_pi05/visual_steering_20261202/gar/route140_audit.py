"""Reproduce the geometry audit from the recorded rollouts or a compact local cache."""
import sys, json
from pathlib import Path
from collections import Counter

import numpy as np

from check139 import detect
from route140_hold import first_open, partial, split


def compact(parent):
    root=Path(parent)/'guided-selection'
    rows={}
    for spec in json.loads((root/'candidates.json').read_bytes()):
        d=root/'rollouts'/spec['label']/'formal/A'
        folders=sorted(d.glob('seed-*'))
        assert len(folders)==192
        for folder in folders:
            seed=int(folder.name[5:])
            k='{}_{}_{}'.format(spec['step'],spec['budget'],seed)
            origin=np.asarray(json.loads((folder/'initial.json').read_bytes())['xyz']).ravel()
            with np.load(folder/'scorer.npz') as f:
                z=f['step_xyz_tcp_grip_qpos'][:300]
            win=json.loads((folder/'result.json').read_bytes())['native_success']
            jaw=np.zeros(len(z))
            for t in (200,250):
                if t<len(z):
                    with np.load(folder/f'input-{t:04}.npz') as f:
                        jaw[t:t+50]=f['actions'][:min(50,len(z)-t),6]
            a=np.c_[z[:,1:15],jaw]
            a[0,:6]=origin
            a[0,-1]=float(win)
            rows[k]=a[np.r_[0,99,149:len(z)]]
    return rows


def classify(w,jaw,origin):
    """A geometry screen for the archived 200- and 250-action proposals, not a score predictor."""
    tags=detect(w,origin,jaw)&{'far','wide','persist'}
    t=first_open(jaw)
    diff=w[:,1:4]-w[:,4:7]
    xy=np.abs(diff[:,:2]).max(1)
    travel=origin[1,1]-w[:,5]
    hand=np.linalg.norm(w[:,1:4]-w[:,7:10],axis=1)
    if t is not None:
        end=min(len(w)-1,((t+1)//50+1)*50-1)
        if xy[t]<=.025 and .007<diff[t,2]<.12 and xy[end]>.05:
            tags.add('ejection')
    new=tags-{'wide'}
    # Require a substantial proposed opening before acting on a partial jaw motion.
    i=np.flatnonzero(jaw[200:]>.30)
    if len(i) and xy[199+int(i[0])]>.06:
        new.add('wide30')
    # No initial lift threshold for the two cases that can begin during lift.
    for start in (200,250):
        if len(w)<=start:
            break
        end=min(len(w),start+50)-1
        if travel[start-1]>.125 and np.min(travel[start:end+1])<.075 and xy[end]>.05:
            new.add('reclose')
        if hand[end]>.10 and jaw[end]<.20 and xy[end]>.05:
            new.add('lost')
        if np.all(jaw[end-19:end+1]>.85) and np.all(hand[end-19:end+1]<.05) and np.all(diff[end-19:end+1,2]>.10):
            new.add('jam')
    if t is not None and xy[t]<=.05 and diff[t,2]>.12 and xy[min(len(w)-1,((t+1)//50+1)*50-1)]>.05:
        new.add('high')
    return tags,new,t


def audit(geo,simulated):
    counts=Counter()
    extra=[]
    misses={}
    old_fp={}
    new_fp={}
    reviewed=[]
    still={}
    for key in geo:
        w,jaw,origin,win=split(geo[key])
        old,more,t=classify(w,jaw,origin)
        base=more.copy()
        near=partial(w,jaw,t)
        if near:
            extra.append(key)
            if key in simulated:
                result=simulated[key]
                assert result['error']<1e-5
                if result['hold'][-1][1]>50:
                    more.add('bouncing')
        groups=[('old',old),('expanded',base),('hold',more)]
        for name,tags in groups:
            counts[name,int(win)]+=int(bool(tags))
        if old and win:
            old_fp[key]=sorted(old)
        if more and win:
            new_fp[key]=sorted(more)
        if not old and not win:
            misses[key]=sorted(more)
        if not more and not win:
            still[key]=None
        if near and key in simulated:
            reviewed.append([key,int(win),simulated[key]['hold'][-1][1]])
    assert set(extra)==set(simulated), 'Run all flagged forecasts before reporting the combined total.'
    return dict(trials=len(geo),order=['failed','successful'],
                counts={name:[counts[name,0],counts[name,1]] for name in ('old','expanded','hold')},
                original_false_positive=old_fp,new_false_positive=new_fp,
                previous_misses=misses,remaining=still,
                preview_eligible=len(extra),preview_coverage=len(reviewed),
                preview_fields=['case','native_success','projected_horizontal_mm'],
                preview=reviewed)


if __name__=='__main__':
    path=Path(sys.argv[1])
    profiles=np.load(path) if path.is_file() else compact(path)
    print(json.dumps(audit(profiles,json.loads(Path(sys.argv[2]).read_bytes())),indent=1))
