"""Offline EE-to-qpos comparisons on native X-VLA tapes. No policy calls or GPU use.

Alongside semantic186.py run from recovery185.cpu's environment:
python -Bu eesmooth186.py 16  # 16 low-priority workers
Outputs in handoff182/x186/eesmooth186. Gripper event indices are preserved. Legacy qpos clips to [0,1].
"""
import os,sys,subprocess,time,contextlib,traceback
from pathlib import Path
from semantic186 import H,read,save,panel,digest
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator
import arm183

OUT=H/'x186/eesmooth186'
WINDOW=160

def fk(c,q):
    """Vectorized equivalent of arm183.Chain.compute(q,pad=0) at EE."""
    n=len(q)
    acc=np.broadcast_to(np.eye(3),(n,3,3))
    off=np.zeros((n,3))
    centers,axes=[],[]
    rot=Rotation.from_rotvec(((q-c.q0)[:,:,None]*c.axes).reshape(-1,3)).as_matrix().reshape(n,6,3,3)
    for k,(center,axis) in enumerate(zip(c.anchors,c.axes)):
        node=rot[:,k]
        centers.append(off+acc@center)
        axes.append(acc@axis)
        off=off+(acc@(center-node@center)[...,None])[...,0]
        acc=acc@node
    R=acc@c.tip[:3,:3]
    x=off+acc@c.tip[:3,3]-.12*R[:,:,0]
    axes=np.stack(axes,axis=1)
    J=np.concatenate((np.cross(axes,x[:,None]-np.stack(centers,axis=1)),axes),axis=2)
    return x,R,J.transpose(0,2,1)

def convert(arms,init,targets,correct=True):
    """Sparse warm start, batched damped Jacobian updates, no retiming."""
    output=[]
    past=np.array(init,dtype=np.float64).reshape(2,7)
    for start in range(0,len(targets),WINDOW):
        y=targets[start:start+WINDOW]
        n=len(y)
        g=y[:,:,7]
        switch=np.flatnonzero(np.any(np.abs(np.diff(g,axis=0))>.25,axis=1))
        ids=np.unique(np.r_[np.arange(0,n,4),n-1,switch,switch+1])
        knots=arm183.project(arms,past,y[ids],pad=0.)[0].reshape(-1,2,7)
        q=PchipInterpolator(ids,knots,axis=0)(np.arange(n)) if n>1 else knots.copy()
        q[:,:,6]=np.clip(g,0,1)
        for j,c in enumerate(arms):
            z=q[:,j,:6]
            if not correct:
                continue
            goal=Rotation.from_quat(np.roll(y[:,j,3:7],-1,axis=-1)).as_matrix()
            reg=.015**2
            for _ in range(3):
                ref=z.copy()
                ref[1:-1]=.25*z[:-2]+.50*z[1:-1]+.25*z[2:]
                pos,R,J=fk(c,z)
                dr=Rotation.from_matrix(goal@R.transpose(0,2,1)).as_rotvec()
                err=np.c_[y[:,j,:3]-pos,.075*dr]
                J[:,3:]*=.075
                JT=J.transpose(0,2,1)
                rhs=JT@err[...,None]+reg*(ref-z)[...,None]
                dz=np.linalg.solve(JT@J+reg*np.eye(6),rhs)[...,0]
                dz/=np.maximum(1.,abs(dz).max(axis=1,keepdims=True)/.24)
                z[:]=np.clip(z+dz,c.lo,c.hi)
        past=q[-1]
        output.append(q)
    return np.concatenate(output).reshape(-1,14)

def metrics(arms,a,cmd):
    dpos,drot,acc=[],[],[]
    for j,c in enumerate(arms):
        q=cmd[:,j*7:j*7+6]
        x,R,J=fk(c,q)
        for idx in (0,len(q)//2,len(q)-1):
            for u,v in zip((x[idx],R[idx],J[idx]),c.compute(q[idx],pad=0.)):
                assert abs(u-v).max()<1e-10
        goal=Rotation.from_quat(np.roll(a[:,j,3:7],-1,axis=-1)).as_matrix()
        dpos.extend(1000*np.linalg.norm(a[:,j,:3]-x,axis=-1))
        drot.extend(np.rad2deg(Rotation.from_matrix(goal@R.transpose(0,2,1)).magnitude()))
        acc.extend(np.rad2deg(np.diff(q,n=2,axis=0)))
        assert np.array_equal(cmd[:,j*7+6],np.clip(a[:,j,7],0,1))
        assert np.all(q>=c.lo-1e-8) and np.all(q<=c.hi+1e-8)
    return dict(mm95=float(np.quantile(dpos,.95)),deg95=float(np.quantile(drot,.95)),
                ddq_rms=float(np.sqrt(np.mean(np.square(acc)))))

def work(rank,n):
    import rebuild as sim
    from sim_cpu79 import prepare_physics
    os.nice(10)
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['VK_DRIVER_FILES']=='/dev/null'
    prepare_physics()
    sim.init()
    arms=arm183.load(H/'x185/kinematics.npz')
    for i in range(48):
        for t,b in enumerate(panel()):
            if (5*i+t)%n!=rank:continue
            s=b['cases'][i][0]
            dest=OUT/f'{t}-{s}.json'
            if dest.exists():continue
            path=H/'native186/scores'/str(t)/'5'/str(s)
            ref=read(path/'result.json')
            old=read(H/f'x186/servo/{t}-{s}.json')
            os.environ['SIM_TWIN_TASK']=sim.tasks[t]
            row=sim.bank(t)['by_seed'][str(s)]
            assert ref['scenes']==b['bank_sha256'] and ref['text']==row['text']
            with np.load(path/'tape.npz') as z:
                state,w,a=z['states'],z['world'],z['commands']
            assert digest(a)==ref['hashes']['commands'] and a.shape==(ref['steps'],16)
            w=np.concatenate((w,state[:,None,26:29],state[:,None,33:36]),1)
            route=a.reshape(-1,2,8)
            init=state[0,:14]
            report=dict(t=t,seed=s,steps=len(a),native=dict(ok=ref['success'],stable=ref['stable'],
                        execution_s=ref['execution_s']),command_sha256=digest(a))
            modes=['dense','batch','pchip']
            if (i+t)%2:modes.reverse()
            for mode in modes:
                start=time.perf_counter()
                if mode=='dense':
                    cmd,_=arm183.project(arms,init,route,pad=0.)
                else:
                    cmd=convert(arms,init,route,mode=='batch')
                elapsed=time.perf_counter()-start
                diag=metrics(arms,route,cmd)
                if mode=='dense':
                    rec=dict(ok=old['ok'],stable=old['stable'],n=old['n'],archived=True)
                else:
                    before=time.perf_counter()
                    with open(os.devnull,'w')as log,contextlib.redirect_stdout(log):
                        rec,_,_=sim.replay(t,s,row,cmd,0,w)
                    assert rec['error']<1e-5
                    rec['physics_s']=time.perf_counter()-before
                report[mode]=dict(**rec,**diag,ik_s=elapsed,qpos_sha256=digest(cmd))
                if mode!='dense':
                    print(t,s,mode,rec,round(elapsed,4),diag,flush=True)
            save(dest,report)

if __name__=='__main__':
    n=int(sys.argv[1]) if len(sys.argv)>1 else 16
    if len(sys.argv)==3:
        try:work(int(sys.argv[2]),n)
        except BaseException:
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    OUT.mkdir(exist_ok=True,parents=True)
    pids=[]
    for i in range(n):
        with (OUT/f'worker{i}.log').open('a') as f:
            pids.append(subprocess.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(n),str(i)],
                                          stdin=subprocess.DEVNULL,stdout=f,stderr=f))
    print([p.pid for p in pids],flush=True)
    codes=[p.wait() for p in pids]
    print(codes,flush=True)
    assert not any(codes)
