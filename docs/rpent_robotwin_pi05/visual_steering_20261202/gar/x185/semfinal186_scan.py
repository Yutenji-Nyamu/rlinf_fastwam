"""A privileged, isolated diagnostic on the remaining scanner grasp miss in scene 537."""
import os,sys,traceback,contextlib,subprocess
from pathlib import Path
import semfinal186 as f
from semfinal186 import se,OUT


def diagnose(task,seed,amount,arms):
    a=se.read(se.OUT/f'{task}-{seed}.json')
    row,raw,w,route=f.get_route(a,arms)
    # In 537, the scanner rises and the grasped article remains on the table.
    prev=se.read(OUT/'base'/f'{task}-{seed}.json')
    u=prev['trials']['extra16']
    assert u['lift_mm'][0]>30 and u['lift_mm'][1]<10
    hand=int(w[0,0,0]<0)
    pts=se.marks(raw,task)
    for (h,j,k),label in list(pts.items()):
        if j==2 and label in ('grasp','release'):
            for i in (0,1):pts[h,i,k]=label+'_end'
    for _ in range(16):
        if not f.add(route,pts):break
    lo,hi=[next(k for (h,j,k),v in pts.items() if h==hand and j==0 and v==kind)
           for kind in ('grasp_pose','grasp_end')]
    y=se.interp(route,pts)
    base,_=se.arm183.project(arms,raw[0],y[1:],pad=0.)
    assert se.digest(base)==u['command_sha256']
    route[lo:hi+1,hand,2]+=amount/1000
    target=se.interp(route,pts)
    cmd,_=se.arm183.project(arms,raw[0],target[1:],pad=0.)
    fixed=np.vstack([cmd,np.tile(cmd[-1],(8,1))])
    result,tr,axis=se.sim.replay(task,seed,row,fixed,0,w,True)
    assert result['error']<=1e-5
    k=result['n']-1
    q=tr['q'][k]
    dz=tr['w'][k,:2,2]-tr['w'][0,:2,2]
    out=dict(t=task,seed=seed,source_hash=a['source_hash'],grasp=[lo,hi],hand=hand,
             adjustment_mm=amount,command_sha256=se.digest(fixed),guides=u['total'],
             end_lift_mm=(dz*1000).tolist(),direct=result,points=se.describe(route,pts))
    if not result['ok'] and (dz>.03).all() and (q[[6,13]]<.2).all():
        direction=se.Rotation.from_quat(np.roll(axis[k,3:],-1)).apply([0.,0.,-1.])
        delta=axis[k,:3]-.04*direction-tr['w'][k,1]
        out['gap_m']=float(np.linalg.norm(delta))
        if out['gap_m']<.21:
            shift=np.empty((2,3))
            shift[hand]=.55*delta
            shift[1-hand]=-.45*delta
            n=max(12,int(np.ceil(np.linalg.norm(shift,axis=1).max()/.003)))
            pose=np.tile(se.arm183.poses(arms,q,pad=0.),(n,1,1))
            pose[...,:3]+=np.linspace(0,1,n+1)[1:,None,None]*shift
            post,_=se.arm183.project(arms,q,pose,pad=0.)
            full=np.vstack([fixed[:k],post,np.tile(post[-1],(8,1))])
            z,_,_=se.sim.replay(task,seed,row,full,k,tr['w'])
            assert z['error']<=1e-5
            out['feedback']=dict(**z,shift_m=shift.tolist(),start=k,command_sha256=se.digest(full))
    return out


def worker(amount):
    global np
    import numpy as np
    import rebuild,arm183
    from scipy.spatial.transform import Rotation,Slerp
    from sim_cpu79 import prepare_physics
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get('VK_DRIVER_FILES')=='/dev/null'
    f.np=np
    se.np,se.sim,se.arm183,se.Rotation,se.Slerp=np,rebuild,arm183,Rotation,Slerp
    os.nice(10)
    with open(os.devnull,'w') as log,contextlib.redirect_stdout(log):
        prepare_physics()
        rebuild.init()
        z=diagnose(4,537,amount,arm183.load(se.H/'x185/kinematics.npz'))
    se.save(OUT/'scan'/f'{amount}.json',z)
    print(amount,z['end_lift_mm'],z['direct'],z.get('feedback'),flush=True)


if __name__=='__main__':
    assert __debug__
    if len(sys.argv)>1:
        try:
            worker(int(sys.argv[1]))
            os._exit(0)
        except BaseException:
            traceback.print_exc()
            os._exit(1)
    from cpu import AP,B,cfg
    env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    procs=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(mm)],cwd=B/'rpent',env=env)
           for mm in (-2,-5,-8,-11)]
    sys.exit(int(any([p.wait() for p in procs])))
