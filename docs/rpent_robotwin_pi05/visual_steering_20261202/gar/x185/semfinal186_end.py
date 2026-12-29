"""Physical terminal timing test on plans that failed two bounded turn budgets."""
from pathlib import Path
import os,sys,traceback,subprocess,contextlib
import semfinal186 as f
from semfinal186 import se,OUT


def retry(a,tag,arms):
    row,raw,w,route=f.get_route(a,arms)
    t,s=a['t'],a['seed']
    prev=se.read(f.target(a,tag))
    marks=se.marks(raw,t)
    for (h,j,k),label in list(marks.items()):
        if j==2 and label in ('grasp','release'):
            for i in (0,1):marks[h,i,k]=label+'_end'
    for _ in range(16):
        if not f.add(route,marks):break
    y=se.interp(route,marks)
    cmd,_=se.arm183.project(arms,raw[0],y[1:],pad=0.)
    trial=prev['trials']['extra16']
    assert trial['command_sha256']==se.digest(cmd) and not trial['stable']
    rec=dict(t=t,seed=s,source_hash=a['source_hash'],tag=tag,initial=trial['total'],
             prefix=se.digest(cmd),n=len(cmd))
    # Do not use a future demonstration. First hold the exact terminal command for 12 cycles.
    hold=np.vstack([cmd,np.tile(cmd[-1],(12,1))])
    r,tr,ax=se.sim.replay(t,s,row,hold,0,w,scan=(t==4))
    assert r['error']<=1e-5
    rec.update(hold=dict(**r,command_sha256=se.digest(hold)))
    if r['ok'] or r['n']!=len(hold) or t not in (2,4):return rec
    # Separate privileged feedback probe, measuring the state at the preceding control tick.
    k=len(hold)-1
    q=tr['q'][k]
    location=tr['w'][k]
    dz=location[:2,2]-tr['w'][0,:2,2]
    rec.update(end_lift_mm=(1000*dz).tolist())
    shift=np.zeros((2,3))
    if t==2:
        side=int(w[0,0,0]<0.)
        gap=float(np.abs(location[0]-location[1]).sum())
        rec['gap_m']=gap
        if q[7*side+6]>.5 or gap>=.15 or dz[1]>.02:return rec
        shift[side,2]=.025
        name='lift'
    else:
        if not ((q[[6,13]]<.2).all() and (dz>.03).all()):return rec
        axis=se.Rotation.from_quat(np.roll(ax[k,3:],-1)).apply([0.,0.,-1.])
        delta=ax[k,:3]-.04*axis-location[1]
        rec['gap_m']=float(np.linalg.norm(delta))
        if rec['gap_m']>.21:return rec
        obj=int(w[0,0,0]<0.)
        shift[obj]=.55*delta
        shift[1-obj]=-.45*delta
        name='axis'
    n=max(12,int(np.ceil(np.linalg.norm(shift,axis=1).max()/.003)))
    hand=se.arm183.poses(arms,q,pad=0.)
    target=np.tile(hand,(n,1,1))
    target[...,:3]+=np.linspace(0,1,n+1)[1:,None,None]*shift
    post,_=se.arm183.project(arms,q,target,pad=0.)
    full=np.vstack([hold[:k],post,np.tile(post[-1],(8,1))])
    z,_,_=se.sim.replay(t,s,row,full,k,tr['w'])
    assert z['error']<=1e-5
    rec.update(feedback=dict(**z,kind=name,shift_m=shift.tolist(),start=k,
                             command_sha256=se.digest(full)))
    return rec


def jobs():
    seen=set()
    for tag in ('base','alternate'):
        for p in sorted((OUT/tag).glob('*.json')):
            if p.name in seen or (OUT/'end'/p.name).exists():continue
            e=se.read(p)
            if e.get('chosen') or 'extra16' not in e['trials']:continue
            a=se.read(se.OUT/p.name if tag=='base' else f.alt.OUT/p.stem/'result.json')
            seen.add(p.name)
            yield tag,a


def worker(index,count):
    global np
    import numpy as np
    import rebuild,arm183
    from scipy.spatial.transform import Rotation,Slerp
    from sim_cpu79 import prepare_physics
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get('VK_DRIVER_FILES')=='/dev/null'
    f.np=np
    se.np,se.sim,se.arm183,se.Rotation,se.Slerp=np,rebuild,arm183,Rotation,Slerp
    os.nice(10)
    prepare_physics()
    rebuild.init()
    arms=arm183.load(se.H/'x185/kinematics.npz')
    errors=0
    for tag,a in se.read(OUT/'end.json')[index::count]:
        p=OUT/'end'/f.target(a,tag).name
        if p.exists():continue
        if (OUT/'hold').exists():break
        try:
            with open(os.devnull,'w') as log,contextlib.redirect_stdout(log):
                z=retry(a,tag,arms)
            se.save(p,z)
            print(p.name,z['hold']['stable'],z.get('feedback',{}).get('stable'),flush=True)
        except Exception:
            errors+=1
            traceback.print_exc()
    return int(bool(errors))


if __name__=='__main__':
    assert __debug__
    if len(sys.argv)>1:
        try:os._exit(worker(*map(int,sys.argv[1:])))
        except BaseException:
            traceback.print_exc()
            os._exit(1)
    from cpu import AP,B,cfg
    batch=list(jobs())
    se.save(OUT/'end.json',batch)
    print('requested',len(batch),flush=True)
    env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    count=min(10,len(batch))
    procs=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(i),str(count)],cwd=B/'rpent',env=env)
           for i in range(count)]
    sys.exit(int(any([p.wait() for p in procs])))
