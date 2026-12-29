"""Audit each training cut against its actual retained rollout, not a different execution mode."""
from collections import Counter
from pathlib import Path
import sys,json,hashlib
import numpy as np
import failuremap186 as fm
from recoverwide_signals import check

def read(p):return json.loads(p.read_bytes())
def sha(u):return hashlib.sha256(u.tobytes()).hexdigest()

def inspect(h,smooth=False):
    d=h/'recoverwide'
    rows=read(d/'frozen.json')['items']
    if smooth:
        rows=read(d/'alternative/frozen.json')['items']
        assert len(rows)==1 and rows[0]['key']=='xrecover186-0-53-smooth'
        d=d/'alternative'
    out=[]
    for r in rows:
        t=r['t'];s=r['seed'];k=r['key'];cut=r['cut'];n=r['n']
        p=h/'native186/scores'/str(t)/'5'/str(s)
        meta,w,st=fm.tape(p,fm.TASKS[t],s)
        with np.load(p/'tape.npz')as f:u=f['commands']
        assert sha(u)==meta['hashes']['commands'] and meta['space']=='ee' and not meta['success']
        file=d/'candidate'/(k+'.npz')
        if not file.exists():file=d/'frames'/k/'execution.npz'
        with np.load(file)as f:
            cmd,q,ee,world,robot,suffix=[f[v]for v in ('act','q','ee','w','robot','suffix')]
        st1=np.concatenate([q,robot],axis=1)
        assert n+1==len(q)==len(world)and list(range(cut,n))==r['starts']
        assert len(cmd)==n and sha(cmd)==r['control'] and np.array_equal(suffix,cmd[len(ee):])
        assert sha(cmd[cut:])==r['suffix']
        assert r['valid'] and r['success'] and r['stable']
        if len(ee):
            assert len(ee)==cut and np.array_equal(ee,u[:cut])and sha(ee)==r['prefix']
            assert r['prefix_type']in ('original','recaptured') and r['control_space']=='ee_then_qpos'
            assert np.array_equal(q[1:cut+1],cmd[:cut])
        else:
            assert sha(cmd[:cut])==r['prefix'] and r['control_space']=='qpos'
            assert r['prefix_type']in ('alternate_ik','controller_only') and np.array_equal(cmd,suffix)
        sl=slice(0,cut+1)
        a=abs(st1[sl]-st[sl]);b=abs(world[sl,:-2]-w[sl]);err=max(float(a.max()),float(b.max()))
        assert abs(err-r['original_error'])<1e-7
        raw=check(t,w,st); used=check(t,world[sl,:-2],st1[sl])
        raw.pop('excessive_carry_arc',None);used.pop('excessive_carry_arc',None)
        if r['prefix_type']=='original':
            assert err<1e-5 and {key:j for key,j in raw.items()if j<=cut}==used
        closed=np.flatnonzero((q[:,[6,13]]<.5).any(1))
        first=int(closed[0]) if len(closed)else None
        teacher=r.get('teacher_used',True)
        if not teacher:
            assert r['mode']=='fixed_x_plan'and r['prefix_type']=='controller_only'
            assert cut==(max(1,first-19)if first is not None else 1)
            kind='control_replay'
        else:
            kind='after_signal'if used else 'pre_grasp'if first is None or cut<first else 'during_motion'
        selected=dict(t=t,seed=s,cut=cut,mode=r['mode'],control=r['control'],first_closure=first,
            planner_steps=len(ee),source=r['prefix_type'],role=kind,used=used,native_at=min(raw.values())if raw else None,
            max_state_error=err,max_object_mm=float(b.max()*1000),
            max_tcp_mm=float(a[:,[26,27,28,33,34,35]].max()*1000))
        out.append(selected)
    assert len({r['control']for r in out})==len(out)==(1 if smooth else 124)
    return dict(items=out,roles=dict(Counter(r['role']for r in out)))
if __name__=='__main__':
    print(json.dumps(inspect(Path(sys.argv[1]),'--smooth' in sys.argv[2:]),separators=(',',':')))
