"""Candidate X186 mask policy and read-only comparison on the deployed X186 deck.

No training hooks or environment changes. The optional priority array has one
row per TRAINING action and four columns (left, right, left jaw, right jaw).
Arm bits 1=xyz, 2=rot6d, 3=both. Jaw 1=opening. Values always come from the
training action, never from an evaluation trajectory.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
if not (HERE/'guide182.py').exists():
    sys.path.extend([str(HERE.parent/'five182'),str(HERE.parent)])
from guide182 import PROB


def candidate(catalog, valid, rank, step, priority=None, seed=1000, explore=.25):
    """Return a [128,160,20] bool mask, preserving X186's per-window count."""
    if catalog.shape!=(128,160,4) or valid.shape!=(128,160):
        raise ValueError('expected the complete X186 rank batch before microbatch slicing')
    if priority is None:
        priority = np.zeros_like(catalog, dtype='u1')
    if priority.shape!=catalog.shape:
        raise ValueError('unexpected priority shape')
    # Use precisely the old ranking RNG and count draws. Count one arm pose
    # (even if complete) or one jaw event as one guide.
    noise = np.empty(catalog.shape,np.float32)
    k = np.empty(128,np.int32)
    for j in range(8):
        s = slice(16*j,16*j+16)
        rng = np.random.default_rng([182,seed,rank,step*8+j])
        noise[s] = rng.random(noise[s].shape,dtype=np.float32)
        k[s] = rng.choice(len(PROB),16,p=PROB)
    must = (catalog==2) & valid[...,None]
    k = np.maximum(k,must.sum((1,2)))
    # Preserve short-window budgets even when adding an opening event.
    k = np.minimum(k,2*valid.sum(1)+((catalog[:,:,2:]>0)&valid[...,None]).sum((1,2)))
    cap = len(PROB)-1
    if k.max()>cap:
        raise ValueError('mandatory count above cap')
    scores = (catalog>0).astype('f4') + noise
    scores[priority>0] += 2
    scores[must] += 5
    scores[:,:,2:][(catalog[:,:,2:]==0)&(priority[:,:,2:]==0)] = -1
    scores[~valid] = -1
    scores = scores.reshape(128,-1)
    rr = np.arange(128)[:,None]
    top = np.argpartition(-scores,cap-1,axis=1)[:,:cap]
    top = top[rr,np.argsort(-scores[rr,top],axis=1)]
    keep = np.zeros_like(scores,bool)
    keep[rr,top] = np.arange(cap)<k[:,None]
    selected = keep.reshape(catalog.shape)
    # One coherent modality across ordinary arm goals. Optional paired
    # exploration may replace one ordinary arm goal with an intermediate
    # point of another modality. Never displace a jaw, branch or priority goal.
    extra = np.random.default_rng([186,seed,rank,step,1])
    kind = extra.choice([3,1,2],size=128,p=[.5,.25,.25])
    arm = selected[:,:,:2]
    flexible = (catalog[:,:,:2]!=2)&(priority[:,:,:2]==0)&valid[...,None]
    ordinary = arm & flexible
    spare = (~arm)&flexible&(catalog[:,:,:2]==0)
    active = (k>1)&(extra.random(128)<explore)&ordinary.any((1,2))&spare.any((1,2))
    rows = np.flatnonzero(active)
    def cell(available):
        choice = np.where(available[rows],noise[rows,:,:2],-1).reshape(len(rows),320)
        idx = choice.argmax(axis=1)
        return rows,idx//2,idx%2
    source = cell(ordinary)
    target = cell(spare)
    arm[source] = False
    arm[target] = True
    code = np.where(priority[:,:,:2]>0,priority[:,:,:2],kind[:,None,None]).astype('u1')
    code[must[:,:,:2]] = 3
    # If a single component was chosen, show a different one. Full poses
    # can be complemented by either a position-only or rotation-only point.
    code[target] = np.where(kind[rows]==3,extra.integers(1,3,len(rows)),3)
    code[~arm] = 0
    mask = np.empty((128,160,20),dtype=bool)
    for a,c in ((0,0),(1,10)):
        mask[:,:,c:c+3] = (code[:,:,a:a+1]&1)!=0
        mask[:,:,c+3:c+9] = (code[:,:,a:a+1]&2)!=0
        mask[:,:,c+9] = selected[:,:,a+2]
    return mask


def priority_for(ids, windows, flags):
    if flags is None:
        return None
    valid = windows.offsets<windows.length[ids,None]
    index = windows.starts[ids,None]+windows.offsets
    return flags[np.where(valid,index,0)]*valid[...,None]


def stats(mask,catalog,valid,priority):
    types = np.stack([mask[:,:,j] for j in (0,3,10,13,9,19)],axis=-1)
    arm = types[:,:,:4:2].astype('u1')+2*types[:,:,1:4:2]
    picked = np.concatenate([arm>0,types[:,:,4:]],axis=-1)
    assert not mask[~valid].any()
    assert (arm[catalog[:,:,:2]==2]==3).all() and picked[catalog==2].all()
    count = picked.sum((1,2))
    kind = np.stack([(arm==j).sum((1,2)) for j in (3,1,2)]+[picked[:,:,2:].sum((1,2))],axis=1)
    all_matches = 0
    if priority is not None:
        p = priority[:,:,:2]
        all_matches = int((((arm&p)==p)&(p>0)).sum()+(picked[:,:,2:]&(priority[:,:,2:]>0)).sum())
    return count,dict(windows=len(mask),events=int(count.sum()),count=np.bincount(count,minlength=21),
        modalities=kind.sum(0), scalar_values=int(mask.sum()), distinct_frames=int(picked.any(2).sum()),
        mixed_windows=int(((kind>0).sum(1)>1).sum()), semantic=int((picked&(catalog==1)).sum()),
        extra_arm=int((picked[:,:,:2]&(catalog[:,:,:2]==0)).sum()), mandatory=int((catalog==2).sum()),
        priority_fully_covered=all_matches, position_only_windows=int(((kind[:,1]>0)&(kind.sum(1)==kind[:,1])).sum()),
        rotation_only_windows=int(((kind[:,2]>0)&(kind.sum(1)==kind[:,2])).sum()))


def compare(steps,flag_path=None,rate=1.):
    from xdata import Windows,STEPS,GUIDE_SEED,guide_mask
    w = Windows()
    if not 1<=steps<=STEPS:
        raise ValueError(steps)
    flags = np.load(flag_path,allow_pickle=False) if flag_path else None
    if flags is not None:
        assert flags.shape==(len(w.action),4) and flags.dtype==np.uint8
        assert flags[:,:2].max()<=3 and flags[:,2:].max()<=1
    acc = {'current':{},'proposal':{}}
    latency = {'current':[],'proposal':[]}
    changed = 0
    for step in np.linspace(0,STEPS-1,steps,dtype=int):
        for rank in (0,1):
            ids = w.draws[step,rank::2]
            valid = w.offsets<w.length[ids,None]
            c = w.catalog[ids]
            p = priority_for(ids,w,flags)
            start = time.perf_counter()
            old = guide_mask(c,valid,rank,int(step))
            middle = time.perf_counter()
            chosen = p
            if p is not None and rate<1.:
                use=np.random.default_rng([186,GUIDE_SEED,rank,int(step),2]).random(128)<rate
                chosen=p*use[:,None,None]
            test = candidate(c,valid,rank,int(step),chosen,GUIDE_SEED)
            end = time.perf_counter()
            latency['current'].append(1000*(middle-start))
            latency['proposal'].append(1000*(end-middle))
            changed += int(np.any(old!=test,axis=(1,2)).sum())
            for tag,mask in [('current',old),('proposal',test)]:
                n,values = stats(mask,c,valid,p)
                if tag=='current':
                    ref = n
                else:
                    assert np.array_equal(ref,n)
                for key,value in values.items():
                    acc[tag][key] = acc[tag].get(key,0)+value
    for tag,x in acc.items():
        x.update(count=x['count'].tolist(),modalities=x['modalities'].tolist(),
                 mean_events=x['events']/x['windows'],mean_values=x['scalar_values']/x['windows'],
                 median_host_mask_ms_per_rank_batch=float(np.median(latency[tag])))
    return dict(priority_table=str(flag_path) if flag_path else None, changed_windows=changed,
                count_differences=0,missed_mandatory=0,modality_order=['pose','xyz','rot6d','jaw'],**acc)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description='Compare masks only, independent of any active training.')
    cli.add_argument('--steps',type=int,default=128)
    cli.add_argument('--priority',type=Path)
    args = cli.parse_args()
    print(json.dumps(compare(args.steps,args.priority),indent=2))
