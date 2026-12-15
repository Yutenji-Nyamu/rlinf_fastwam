"""Offline intervention probes. No tagging, training or online policy changes."""
from pathlib import Path
import numpy as np
import json,sys
from collections import Counter

def analyze(folder,bank):
    seeds=json.loads(bank.read_bytes())["seeds"]
    assert len(set(seeds))==192
    results={}
    for name in ["base","slot1-final","slot1-best","slot1-early","regrasp-early","regrasp-best","regrasp-final","regrasp50k-early","regrasp50k-final","regrasp50k-best"]:
        root=folder/f'cabinet-{name}-cabinet-train-origin192-v1/formal/A'
        if not root.is_dir():continue
        pairs={};d=Counter()
        for seed in seeds:
            p=root/f'seed-{seed}'
            ok=json.loads((p/'result.json').read_bytes())['native_success']
            b=np.array(json.loads((p/'initial.json').read_bytes())['xyz'])
            with np.load(p/'scorer.npz')as f:x=f['step_xyz_tcp_grip_qpos']
            pull=b[1,1]-x[:,5]; z=x[:,3]-b[0,2]; dx=x[:,1]-x[:,4]; g=x[:,13]
            t=np.flatnonzero((pull>.125)&(z>.08)&(dx<-.10)&(np.abs(x[:,1]-x[:,7])<.06)&(g>.02)&(g<.5)&(np.r_[0,np.diff(g)]>.02))
            peak=pull.argmax()
            right='short' if pull[peak]<.125 else ('reclosed' if pull[peak:].min()<.075 else None)
            d["success"]+=int(ok)
            if len(t):d['left_on_win' if ok else 'left_on_loss']+=1
            if right:d[right+('_on_win' if ok else '_on_loss')]+=1
            # Online probe. Only past and current samples are used in the alarm.
            # Test for loss of travel, or a sustained pull with no progress while holding the item.
            carry=(np.linalg.norm(x[:,1:4]-x[:,7:10],axis=1)<.10)&(g<.5)&(z>.06)
            history=np.maximum.accumulate(pull)
            snap=np.flatnonzero((history>=.125)&(pull<.075)&carry)
            closed=(x[:,14]<=.5)
            held=closed&carry&(history<.125)
            length=np.arange(1,len(x)+1)
            run=length-np.maximum.accumulate(np.where(held,0,length))
            best=np.flatnonzero((run>=50)&(pull<.075))
            early=np.flatnonzero((run>=75)&(pull<.125))
            signals=[(int(z[0])+1,k)for z,k in [(snap,'reclose'),(best,'stuck'),(early,'short')]if z.size]
            # Check for a genuine stall rather than counting time during a useful pull.
            legacy=min(signals,default=(None,None))[0]
            if legacy:d["legacy_on_"+("win" if ok else "loss")]+=1
            stalled=np.flatnonzero((run>=30)&(history-np.r_[np.zeros(29),history[:-29]]<.005))
            now=[(int(s[0])+1,k)for s,k in [(snap,'reclose'),(stalled,'stalled')]if s.size]
            alarm,why=min(now,default=(None,None))
            if alarm:d[why+('_alarm_win' if ok else '_alarm_loss')]+=1
            if len(t) or right or not ok or alarm or legacy:
                pairs[str(seed)]=dict(ok=bool(ok),step=int(t[0])+1 if len(t)else None,peak_cm=round(float(100*pull[peak]),2),right=right,alarm=alarm,why=why,legacy=legacy,final_cm=round(float(100*pull[-1]),2))
        results[name]=dict(histogram=dict(d),cases=pairs)
        print(name,dict(d))
    return results
if __name__=="__main__":
    rows=analyze(Path(sys.argv[1]),Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(rows))
