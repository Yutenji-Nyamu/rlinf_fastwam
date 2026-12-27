"""Live RGB execution. The offset variant overlaps prediction and a five-tick queue."""
import sys,os,time,traceback
from pathlib import Path
import numpy as np
from agent import Episode,options,start,Network
from arm183 import project

def controls(ep,pose):
    dest=pose.astype(float).copy()
    dest[:,:,7]=(dest[:,:,7]>.5).astype(float)
    q,err=project(ep.arms,ep.q.reshape(-1),dest)
    if np.any(~np.isfinite(q))or np.max(abs(q))>10:raise ValueError('invalid IK')
    # Bound the rate at which each arm target can move.
    q0=ep.q.copy()
    saturation=0
    for i,u in enumerate(q):
        diff=u.reshape(2,7)[:,:6]-q0[:,:6]
        lim=np.clip(diff,-.18,.18)
        saturation+=bool((lim!=diff).any())
        q0[:,:6]+=lim
        u.reshape(2,7)[:,:6]=q0[:,:6]
    return q,err,saturation
def play(a,b,net,seed,mode):
    assert a.live and mode in ('direct','offset')
    out=a.root/(mode+'-'+str(seed));ep=Episode(b,seed,a.data,out,True,a.record)
    pending=None
    rig=os.environ.get('ORA_RIG','yam')
    import json
    meta={} if a.readout is None else json.loads(a.readout.with_name('fit.json').read_bytes())
    assert not meta or meta['rig']==rig
    try:
        for i in range(a.turns):
            s=len(ep.actions)
            obs=out/f'obs{i:03d}.npz';pred=out/f'pred{i:03d}.npz'
            np.savez_compressed(obs,rgb=ep.frame(),tcp=ep.tcp())
            rec=net.ask(obs=obs,pred=pred,text=ep.text)
            with np.load(pred)as f:pose=f['raw']
            if mode=='offset'and pending is not None:ep.execute(pending)
            if ep.stopped():break
            q,e,clip=controls(ep,pose)
            ep.log(turn=i,observed=s,apply=len(ep.actions),policy=rec,ik_max_mm=float(np.max(e[:,:,0])*1000),saturated=clip)
            if mode=='direct':ep.execute(q)
            else:
                if pending is None:ep.execute(np.tile(ep.q.reshape(1,14),(5,1)))
                pending=q
            if i%5==0:
                print('CHUNK',mode,seed,i,'cost',rec['seconds'],'grips',ep.q[:,6].tolist(),
                      'pos',np.round(ep.tcp()[:,:3],3).tolist(),flush=True)
            if ep.stopped():break
        return ep.finish(model='ora',tuned=a.readout is not None,mode=mode,rig=rig,training_cases=meta.get('episodes',[]),head_hash=meta.get('sha256'),controller='FSQ-IK',step_cap=ep.step_lim)
    finally:ep.close()
def run(a):
    b=start(a)
    net=Network(a,'oraworker.py',([a.readout] if a.readout else []))
    try:
        for seed in a.seeds:
            for mode in a.modes:
                if play(a,b,net,seed,mode):return
    finally:net.close()
if __name__=='__main__':
    try:
        p=options();p.add_argument('--readout',type=Path)
        run(p.parse_args());sys.stdout.flush();os._exit(0)
    except Exception:
        traceback.print_exc();sys.stderr.flush();os._exit(1)
