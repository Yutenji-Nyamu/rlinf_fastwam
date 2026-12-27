"""Find if Ora actions re-anchored on the *measured* robot can execute an RT2 demo.
These rollouts are for building supervised targets. They are never scored as models.
"""
import os,sys,json,traceback
from pathlib import Path
import numpy as np
from agent import Episode,options,start,Network
from oralive import controls
from arm183 import poses
from roundtrip import resample

def run(a,b,net,seed,mode):
    how,rate=mode.split('_')
    rate=float(rate)
    out=a.root/(mode+'-'+str(seed))
    if (out/'result.json').is_file():return
    ep=Episode(b,seed,a.data,out,a.live,a.record)
    try:
        q=np.vstack([ep.q.ravel(),np.load(a.data/'paired'/(str(seed)+'-reference.npz'))['q']])
        n=int(np.ceil((len(q)-1)/(rate*5)))
        sample=np.arange(n*5)*rate+1.
        cmd=resample(q,sample)
        goals=np.stack([poses(ep.arms,u)for u in cmd]).reshape(n,5,2,8)
        prior=np.load(a.data/'round'/(str(seed)+'_1.00_binary.npz'))['ids'] if how=='recorded' else None
        states=[];tokens=[];target=[];error=[];frames=[]
        for i,y in enumerate(goals):
            tcp=ep.tcp()
            request=dict(targets=y)if prior is None else dict(ids=prior[i])
            ret=net.ask(anchor=tcp,**request)
            pose=np.asarray(ret['decoded'])
            states.append(tcp);tokens.append(ret['ids']);target.append(y)
            if a.live:frames.append(ep.frame())
            tape,e,clip=controls(ep,pose)
            delta=np.linalg.norm(y[...,:3]-pose[...,:3],axis=-1)
            error.append(delta)
            ep.log(turn=i,ids=ret['ids'],max_mm=float(delta.max()*1000),saturated=clip)
            ep.execute(tape)
            if ep.stopped():break
        np.savez_compressed(out/'labels.npz',states=states,ids=tokens,target=target,error=error,images=frames)
        ep.finish(model='none',diagnostic='online-FSQ-'+mode,source='expert',chunks=len(tokens))
    finally:ep.close()
def main(a):
    b=start(a);net=Network(a,'codec_only.py')
    try:
        for seed in a.seeds:
            for mode in a.modes:run(a,b,net,seed,mode)
    finally:net.close()
if __name__=='__main__':
    try:main(options().parse_args());sys.stdout.flush();os._exit(0)
    except Exception:
        traceback.print_exc();sys.stderr.flush();os._exit(1)
