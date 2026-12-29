"""Compare genuinely sparse event sets. Do not use support-dense points as semantic labels."""
import os, sys, contextlib, json
from pathlib import Path
import semantic186 as se
import numpy as np

def run(t,s,arms):
    os.environ['SIM_TWIN_TASK']=se.sim.tasks[t]
    bank=se.sim.bank(t)
    source,p=se.find(t,s)
    row=bank['by_seed'][str(s)]
    prev=se.read(se.OUT/f'{t}-{s}.json')
    act,q,w=se.source(t,s,row,bank['sha256'],source,p)
    assert prev['trials']['original']['stable'] and prev['source_hash']==se.digest(act)
    raw=np.vstack((q[0],act)).astype(float)
    route=np.stack([se.arm183.poses(arms,a,pad=0.) for a in raw])
    route[...,7]=route[...,7].clip(0,1)
    anchors=se.marks(raw,t)
    variants=dict(event=anchors)
    hold=anchors.copy()
    for (side,kind,k),event in anchors.items():
        if kind==2 and event in ('grasp','release'):
            for j in (0,1):hold[side,j,k]=event+'_end'
    variants['contact']=hold
    extra=hold.copy()
    for side in range(2):
        edges=sorted([0]+[k for a,f,k in hold if a==side and f==0])
        for lo,hi in zip(edges,edges[1:]):
            if hi-lo<24:continue
            # Long waits, lifts and clearance. At most one extra pose in each long span.
            curved=(route[lo:hi+1,side,:3]-np.linspace(route[lo,side,:3],route[hi,side,:3],hi-lo+1))
            err=np.linalg.norm(curved,axis=-1)
            if err.max()>.01:
                for j in (0,1):extra[side,j,lo+int(err.argmax())]='bend'
    variants['bend']=extra
    out={}
    for name,points in variants.items():
        if name=='event':r=prev['trials']['semantic']
        else:
            x=se.interp(route,points)
            cmd,err=se.arm183.project(arms,raw[0],x[1:],pad=0.)
            r,_,_=se.sim.replay(t,s,row,cmd,0,w)
            assert r['error']<=1e-5
        out[name]=dict(stable=bool(r['ok'] and r['stable']),fields=len(points),
                       arm_times=sum(f==0 for h,f,k in points),jaw=sum(f==2 for h,f,k in points))
    return dict(t=t,seed=s,variants=out)
if __name__=='__main__':
    if sys.argv[1]=='panel':
        import subprocess
        from cpu import AP,B,cfg
        jobs=int(sys.argv[2])
        assert 1<=jobs<=16
        procs=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),'lane',str(i),str(jobs)],
            cwd=B/'rpent',env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')) for i in range(jobs)]
        sys.exit(max(p.wait() for p in procs))
    if sys.argv[1]=='start':
        from cpu import AP,B,cfg
        import subprocess
        tasks=[(i,p['cases'][0][0])for i,p in enumerate(se.panel())]
        ps=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(i),str(s)],cwd=B/'rpent',
             env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')) for i,s in tasks]
        sys.exit(max(p.wait() for p in ps))
    from sim_cpu79 import prepare_physics
    import arm183,rebuild
    from scipy.spatial.transform import Rotation,Slerp
    se.sim,se.arm183,se.np,se.Rotation,se.Slerp=rebuild,arm183,np,Rotation,Slerp
    os.nice(10)
    if sys.argv[1]=='lane':
        import time,traceback
        prepare_physics()
        rebuild.init()
        arms=arm183.load(se.H/'x185/kinematics.npz')
        scenes=[(t,q['cases'][i][0]) for i in range(48) for t,q in enumerate(se.panel())]
        jobs=scenes[int(sys.argv[2])::int(sys.argv[3])]
        pending=set(jobs)
        errors=[]
        last=time.monotonic()
        while pending and not (se.OUT/'hold').exists():
            for t,s in jobs:
                if (t,s) not in pending:continue
                dest=se.H/'semthin186'/f'{t}-{s}.json'
                p=se.OUT/dest.name
                if not p.exists():continue
                pending.remove((t,s))
                last=time.monotonic()
                ref=se.read(p)
                if dest.exists() or 'semantic' not in ref['trials']:continue
                try:
                    with open(os.devnull,'w') as log,contextlib.redirect_stdout(log):
                        r=run(t,s,arms)
                    se.save(dest,r)
                    print('contact',t,s,[k for k,v in r['variants'].items()if v['stable']],flush=True)
                except Exception:
                    errors.append((t,s))
                    traceback.print_exc()
            if time.monotonic()-last>600:break
            if pending:time.sleep(5)
        print('unavailable',sorted(pending),'errors',errors,flush=True)
        os._exit(int(bool(errors or pending)))
    with open(os.devnull,'w') as log,contextlib.redirect_stdout(log):
        prepare_physics()
        rebuild.init()
        r=run(int(sys.argv[1]),int(sys.argv[2]),arm183.load(se.H/'x185/kinematics.npz'))
    se.save(se.H/'semthin186'/f"{r['t']}-{r['seed']}.json",r)
    print(json.dumps(r),flush=True)
    os._exit(0)
