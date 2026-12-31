"""Replay every available first-block draft for handover and scanning with original seeds."""
from pathlib import Path
import os,sys,subprocess,json
from budgetslice188 import job,C,W

def work():
    import numpy as np,xremedy186_pack as pack,rebuild
    from unittest.mock import patch
    init=rebuild.init
    held=[]
    def hold():
        held.append(init())
        return held[0]
    os.nice(13)
    with patch.object(rebuild,'init',hold):pack.init()
    # No subsequent state or goal is carried over across drafts.
    allcases=[]
    for t,s in [(1,74),(4,490)]:
        d=C/f'{t}-{s}-pi'
        r=job.read(d/'result.json')
        ids=[j for j,h in enumerate(r['history'])if not h['start']]
        row=pack.sim.bank(t)['by_seed'][str(s)]
        trials={}
        frames=[]
        with np.load(d/'executed.npz')as x:
            world=x['world']; issued=x['commands']
        for j in ids+[None]:
            a=np.load(d/(f'applied-{ids[-1]:03d}.npy'if j is None else f'frame-{j:03d}.npy'))
            key=job.digest(a)
            if key not in trials:
                z,res=pack.replay(t,s,row,np.empty((0,16)),a.astype(float),{},strict=False)
                y=z['w'][:,:2]
                assert np.max(np.abs(y[0]-world[0]))<1e-5
                peak=[round(float(h)*1000,1)for h in (y[:,:,2].max(0)-y[0,:,2])]
                last=[round(float(h)*1000,1)for h in (y[-1,:,2]-y[0,:,2])]
                trials[key]=dict(draft=len(frames),peak=peak,last=last,success=bool(res['ok']),steps=res['n'],
                                 distance_xy=round(float(np.linalg.norm(y[-1,0,:2]-y[-1,1,:2]))*1000,1))
                # Commanded closure, table displacement and motion when the command closes.
                hand=0 if t==1 else 1
                target=hand
                u=a[:res['n'],hand*7+6]
                k=np.flatnonzero((u[1:]<.5)&(u[:-1]>=.5))+2
                if len(k):
                    j0=int(k[0])
                    xy=y[:,target,:2];z0=z['w'][:,2+hand]
                    mm=lambda v:np.round(np.asarray(v,dtype=float)*1000,2).tolist()
                    trials[key].update(close=j0,object_start=mm(xy[0]),object_shift=mm(xy[j0]-xy[0]),
                        tcp_at_close=mm(z0[j0]),wrist_change=mm(z0[j0]-z0[max(0,j0-10)]),
                        lift20=mm(y[min(j0+20,len(y)-1),target,2]-y[0,target,2]),
                        object_shift5=mm(xy[min(j0+5,len(y)-1)]-xy[0]))
                if j is None:
                    n=res['n']
                    assert np.allclose(a[:n],issued[:n],atol=1e-5)
                    assert np.max(abs(y-world[:n+1,:2]))<1e-5
            frames.append(dict(trials[key]))
        allcases.append(dict(t=t,s=s,review=len(ids),trials=frames))
        print('checked',t,s,len(trials),flush=True)
    job.save(W/'events189.json',allcases)
    os._exit(0)
if __name__=='__main__':
    if len(sys.argv)>1:work()
    from cpu import AP,B,cfg
    env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
    assert (W/'slices188.json').exists() and (C/'done.json').exists()
    sys.exit(subprocess.call([AP,'-Bu',__file__,'worker'],cwd=B/'rpent',env=env))
