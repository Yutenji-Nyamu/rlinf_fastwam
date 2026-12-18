"""Offline expert-constraint pilot. At inference pass only the live tool's own plan to thin()."""
from pathlib import Path
import json, sys
import numpy as np
from nested import ranks, CHANNELS


def windows(state, action, horizon=50):
    """One start per episode step. Separate padding from real, possibly zero-valued actions."""
    length=len(action)
    now=np.arange(length)
    j=now[:,None]+np.arange(horizon)
    valid=(j<length)
    return state,action[np.minimum(j,length-1)],valid


def mask_grid(state, plan, valid, budgets):
    """Each budget counts times in one of [L arm,R arm,L claw,R claw]. No future observations."""
    known=np.zeros_like(plan,dtype=bool)
    lengths=valid.sum(1)
    for n in np.unique(lengths):
        rows=np.flatnonzero(lengths==n)
        values=np.concatenate((state[rows,None],plan[rows,:n]),axis=1)
        for c,sl in enumerate(CHANNELS):
            desired=budgets[rows,c].clip(0,n)
            k=int(desired.max())
            if not k:continue
            rr=ranks(values[:,:,sl],k)-1
            a,b=np.nonzero(np.arange(k)<desired[:,None])
            known[rows[a],rr[a,b],sl]=True
    return known


def condition(noisy,guide,known,valid):
    """Call after action normalization. Use the same substitution on every denoising step."""
    if np.any(known & ~valid[...,None]):
        raise ValueError("Guidance outside the current trajectory segment")
    loss_mask=valid[...,None] & ~known
    return np.where(known,guide,noisy),loss_mask


def segment_inputs(accepted, noise, tau, guide, known, count):
    """Single live decision, normalized actions. count affects the teacher only.

    Provide the unedited, PRE-decision plan and mask. Suffix actions beyond count may
    belong to a new decision. Replace them before mixing noise, not just in the loss.
    """
    if not 0 < count <= len(accepted): raise ValueError("no usable segment")
    safe=np.array(accepted,copy=True)
    safe[count:]=safe[count-1]
    noisy=(1.-tau)*safe + tau*noise
    valid=np.arange(len(safe))[:,None]<count
    return np.where(known,guide,noisy),np.where(valid & ~known,noise-safe,0.),valid & ~known


def audit(z,seed=111):
    import pyarrow.parquet as pq
    rng=np.random.default_rng(seed)
    raw=json.loads((z/'regrasp-v1/clean-pools.json').read_bytes())['raw']
    cases=set(json.loads((z.parents[1]/'public/cabinet-train-origin192-v1.json').read_bytes())['seeds'])
    rows=[]
    # Exercise 0 to 12, independent sparsity and occasional full channels. Not a training schedule.
    for i,row in enumerate(raw):
        scene=json.loads((z/f'review-v2/episode_{i:06d}.json').read_bytes())['seed']
        path=Path(row['root'])/f'data/chunk-000/episode_{i:06d}.parquet'
        cols=pq.read_table(path,columns=['observation.state','action'],use_threads=False)
        s,a=[np.stack(c.to_pylist())for c in cols.columns]
        assert a.shape==s.shape==(len(a),14) and np.array_equal(s[1:],a[:-1])
        now,target,valid=windows(s,a)
        budgets=rng.choice([*range(13),50],(len(a),4))
        budgets[rng.random(len(a))<.10]=0
        known=mask_grid(now,target,valid,budgets)
        counts=np.stack([known[:,:,sl.start].sum(1) for sl in CHANNELS],1)
        assert np.array_equal(counts,np.minimum(valid.sum(1)[:,None],budgets))
        guide=np.where(known,target,0)
        noisy=rng.standard_normal(target.shape).astype(np.float32)
        x,supervised=condition(noisy,guide,known,valid)
        assert np.array_equal(x[known],target[known]) and np.array_equal(x[~known],noisy[~known])
        assert np.array_equal(supervised|known,np.broadcast_to(valid[...,None],target.shape))
        assert not np.any(supervised&known)
        # Check that discarding the next decision cannot leak its actions into this one.
        # A synthetic cut exercises the isolation rule. The guide is fixed before this change.
        n=1+i%49
        q=target[0].copy()
        keep=known[0].copy()
        values=guide[0].copy()
        keep[-1,0]=True
        values[-1,0]=q[-1,0]
        first=segment_inputs(q,noisy[0],.4,values,keep,n)
        q[n:]+=10
        second=segment_inputs(q,noisy[0],.4,values,keep,n)
        assert all(np.array_equal(x,y) for x,y in zip(first,second))
        assert not first[2][n:].any() and first[0][-1,0]==values[-1,0]
        rows.append(dict(episode=i,scene=scene,shared=scene in cases,starts=len(a),full=int(valid.all(1).sum()),
             autonomous=int((~known.any((1,2))).sum()),direct=int((~supervised.any((1,2))).sum()),
             known=int(known.sum()),known_zero_claw=int(((target[:,:,[6,13]]==0)&known[:,:,[6,13]]).sum()),
             targets=int(supervised.sum()),pad=int((~valid).sum()*14)))
    return dict(seed=seed,cut_tests=len(rows),totals={key:sum(t[key]for t in rows) for key in list(rows[0])[2:]},episodes=rows)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]))))
