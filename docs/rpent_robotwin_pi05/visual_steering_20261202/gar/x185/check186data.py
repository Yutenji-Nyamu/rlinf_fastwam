"""CPU witness on the deployed X186 deck. No writes to frames, weights or queue."""
import json
import numpy as np
from xdata import BATCH, STEPS, D, FK, Frames, Windows, GUIDE_SEED, guide_mask, read
from guide182 import targets, COLUMNS
from xmodel import encode
from goals186 import sparse
from semguide186 import RATE


def check():
    w = Windows()
    optional = np.zeros(3,dtype=int)
    mandatory = 0
    checked = 0
    for step in (0,249,499,500,749,999,15000,STEPS-1):
        received = []
        for rank in (0,1):
            ids,state,action,mask,valid = w.batch(step,rank)
            assert np.isfinite(state).all() and np.isfinite(action).all()
            assert len(ids)==BATCH//2==128 and not mask[~valid].any()
            assert np.array_equal(mask,w.batch(step,rank)[3])
            received.append(ids)
            old = np.concatenate([targets((w.catalog,w.length),r,GUIDE_SEED,rank,8*step+j)
                                  for j,r in enumerate(ids.reshape(8,16))])[...,COLUMNS]
            c = w.catalog[ids]
            assert np.array_equal(guide_mask(c,valid,rank,step,(1.,0.,0.)),
                                  old[...,[0]*9+[2]+[1]*9+[3]])
            # Under semantic sampling the budget is unchanged while the selected
            # events can differ. Mandatory forks and untouched windows stay exact.
            use=np.random.default_rng([186,GUIDE_SEED,rank,step,2]).random(len(ids))<RATE
            legacy=guide_mask(c,valid,rank,step)
            assert np.array_equal(mask[~use],legacy[~use])
            jaws=mask[:,:,[9,19]]
            assert jaws[c[:,:,2:]==2].all()
            count=jaws.sum((1,2))
            for arm,k in enumerate((0,10)):
                pos = mask[:,:,k:k+3]
                rot = mask[:,:,k+3:k+9]
                assert np.array_equal(pos.all(2),pos.any(2))
                assert np.array_equal(rot.all(2),rot.any(2))
                kind = pos.all(2).astype(int)+2*rot.all(2)
                count+=(kind>0).sum(1)
                fixed = c[:,:,arm]==2
                assert (kind[fixed]==3).all()
                mandatory += int(fixed.sum())
                optional += np.bincount(kind[~fixed],minlength=4)[[3,1,2]]
            assert np.array_equal(count,old.sum((1,2)))
            checked += len(ids)
        assert np.array_equal(np.stack(received,-1).reshape(-1),w.draws[step])

    frames = Frames()
    fk = FK()
    # Compare a complete q waypoint to independent direct EE fields for
    # each newly added trajectory. These tests never read a hidden target at inference.
    ids = np.flatnonzero(frames.lookup[:,0]>=2713)
    assert len(ids)==18001
    joint = []
    for _,path in frames.sources[2713:]:
        joint.append(np.load(path+'/q.npy',mmap_mode='r')[-1])
    raw = np.stack(joint)
    assert raw.shape==(86,14)
    encoded = encode(fk.ee(raw))
    first,last = [],[]
    for i,q in enumerate(raw):
        for side,a in enumerate(('left','right')):
            first.append(dict(slot=i+1,offset=7*side,values=q[7*side:7*side+6]))
            first.append(dict(slot=i+1,offset=7*side+6,values=[q[7*side+6]]))
            v = encoded[i,side*10:side*10+10]
            last.append(dict(slot=i+1,arm=a,xyz=v[:3]))
            last.append(dict(slot=i+1,arm=a,rot6d=v[3:9]))
            last.append(dict(slot=i+1,arm=a,opening=np.clip(q[side*7+6],0.,1.)))
    q_goal,q_mask = sparse(fk,first)
    ee_goal,ee_mask = sparse(None,last)
    assert np.array_equal(q_mask,ee_mask) and q_mask[:len(raw)].all() and not q_mask[len(raw):].any()
    np.testing.assert_allclose(q_goal,ee_goal,atol=1e-6,rtol=0)
    np.testing.assert_allclose(q_goal[:len(raw)],encoded,atol=1e-6,rtol=0)
    end_ids = ids[w.length[ids]==1]
    assert len(end_ids)==len(raw)
    np.testing.assert_allclose(encoded,w.action[w.starts[end_ids]],atol=1e-6,rtol=0)
    print(json.dumps(dict(windows=checked, mandatory=mandatory, optional_full_xyz_rot=optional.tolist(),
                          ee_pairs=len(raw), new_rows=len(ids), max_control_error=float(np.max(abs(q_goal-ee_goal))),
                          pose_mix=read(D/'prepared.json')['pose_mix'],semantic_rate=RATE)))


main = check

if __name__=='__main__':
    check()
