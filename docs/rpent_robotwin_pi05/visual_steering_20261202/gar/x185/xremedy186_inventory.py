"""Verify every selected candidate and list trajectories eligible for later camera recapture."""
import numpy as np
import hashlib, sys, json
from pathlib import Path

def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()

def inventory(root):
    items=[]
    for arm in ('trial','push','retarget','direct','restage','retry','followup','scan'):
        for p in sorted((root/arm).glob('*.npz')):
            info=json.loads(p.with_suffix('.json').read_bytes())
            special=arm in ('push','retarget')
            t,s=(1,24) if special else (info['t'],info['seed'])
            row=(info if special else info['trials'])[-1]
            if special:info={}
            assert row['ok'] and row['stable']
            if arm in ('trial','direct'):
                assert row['replay_ok'] and row['replay_abs']==0
            else:assert row['verified']
            cut=row['cut']
            with np.load(p)as f:
                act,y=f['act'],f['w']
                q=f['q'] if 'q'in f else f['states'][:,:14]
                n=len(y)-1
                assert n==len(q)-1==row.get('n',row.get('steps'))
                assert np.isfinite(q).all() and np.isfinite(y).all() and np.isfinite(act).all()
                assert n>cut
                ref=root.parent/'native186/scores'/str(t)/'5'/str(s)/'tape.npz'
                with np.load(ref)as old:
                    world=old['world'][:cut+1]
                    obj=float(abs(world-y[:cut+1,:-2]).max())
                    positions=old['states'][:cut+1]
                    err=float(abs(q[:cut+1]-positions[:,:14]).max())
                    tip=float(abs(y[:cut+1,-2:]-positions[:,[26,27,28,33,34,35]].reshape(cut+1,2,3)).max())
                    hybrid='ee'in f
                    if hybrid:
                        assert np.array_equal(f['ee'],old['commands'][:cut])
                        assert digest(f['ee'])==(info.get('prefix_sha') or row['prefix'])
                        assert digest(act)==(info.get('suffix_sha') or row['suffix'])
                        assert len(act)==n-cut
                    else:
                        assert digest(act)==(info.get('sha') or row['sha'])
                        assert len(act)==n
                # The original replay test additionally checks real arm positions and rotations.
                exact=hybrid and max(obj,err,tip,row.get('original_abs',0))<1e-5
                if arm in ('trial','push','retarget'):assert exact
                jump=abs(np.diff(q[cut:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0)).max()
                items.append(dict(task=t,seed=s,branch=arm,key=p.stem,cut=cut,n=n,
                    prefix='original' if exact else 'recaptured' if hybrid else 'alternate_ik',
                    object_mm=round(1000*obj,6),tcp_mm=round(1000*tip,6),q_max=err,
                    suffix_dq_max=float(jump),peak0_mm=round(float(1000*(y[:,0,2]-y[0,0,2]).max()),2),
                    start_count=n-cut,sha=digest(act)))
    print(json.dumps(items,separators=(',',':')))
if __name__=='__main__':
    inventory(Path(sys.argv[1]))
