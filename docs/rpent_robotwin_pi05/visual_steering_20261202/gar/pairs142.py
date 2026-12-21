"""Compare outcomes at matched seeds and measure only commands actually executed."""
from collections import Counter
import json
import numpy as np


def describe(xs):
    if not xs:
        return dict(n=0)
    x=np.asarray(xs)
    assert np.isfinite(x).all()
    return dict(n=len(xs),median=float(np.median(x)),p90=float(np.percentile(x,90)),peak=float(x.max()))


def stats(case):
    with np.load(case/'executed142.npz',allow_pickle=False) as f:
        act=f['issued14']
        goal=f['guide14']
        mask=f['known14']
    assert act.shape==goal.shape==mask.shape and act.shape[1]==14
    errors=abs(goal-act)
    arm=mask.copy()
    arm[:,[6,13]]=False
    wrist=abs(np.diff(act[:,[5,12]],axis=0))
    return (np.rad2deg(errors[arm]).tolist(),errors[mask & ~arm].tolist(),
            float(np.rad2deg(wrist.max(initial=0.))))


def paired(base,current):
    assert base.keys()==current.keys()
    win=sorted(k for k,v in current.items() if v and not base[k])
    lose=sorted(k for k,v in base.items() if v and not current[k])
    return dict(rescued=win,lost=lose,net=len(win)-len(lose))


def analyze(root,specs,seeds):
    ref=None
    summaries=[]
    for spec in specs:
        folder=root/'rollouts'/spec['label']/'formal/A'
        score={}
        angles=[]
        grips=[]
        jumps={}
        review=Counter()
        timing=[]
        for seed in seeds:
            case=folder/f'seed-{seed}'
            read=lambda name:json.loads((case/name).read_bytes())
            score[seed]=bool(read('result.json')['native_success'])
            a,b,j=stats(case)
            angles.extend(a)
            grips.extend(b)
            jumps[str(seed)]=j
            if spec.get('channel')==5:
                for line in (case/'reaction.jsonl').read_bytes().splitlines():
                    row=json.loads(line)
                    decision=row['decision']
                    if decision['route']=='review':
                        review[decision.get('reason','other')]+=1
                    if 'cpu_s' in decision and row['outcome']!='reobserved':
                        timing.append(decision['cpu_s'])
        if spec['budget']==0:
            ref=score
            step=spec['step']
        assert step==spec['step']
        summaries.append(dict(label=spec['label'],success=sum(score.values()),**paired(ref,score),
            guide_joint_abs_deg=describe(angles),guide_grip_abs=describe(grips),
            wrist_jump_deg=describe(list(jumps.values())),wrist_jump_by_seed=jumps,
            review=dict(review),cpu_preview_s=describe(timing)))
    return summaries
