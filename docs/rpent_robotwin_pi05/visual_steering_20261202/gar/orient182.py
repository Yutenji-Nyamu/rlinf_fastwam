"""Transfer the relative scanner/box grasp, including in-plane yaw, to missed grasps."""
from splice182 import *
from scipy.optimize import least_squares
def rotation(q):return Rotation.from_quat(np.roll(q,-1))
@lru_cache(64)
def grab(i):
    meta=read(root(4,i)/'meta.json')
    ep=make(4,meta['seed'],meta['params'])
    try:return tuple(rotation(p.get_pose().q)for p in (ep.task.scanner,ep.task.object))
    finally:close(ep)
def inverse(robot,x,world,goal,change,frac):
    base=robot.fk(x);R=rotation(base[3:])
    delta=Rotation.from_rotvec(change*frac)
    wp=base[:3]+(goal-world)*frac+delta.apply(base[:3]-world)-(base[:3]-world)
    desired=delta*R
    def loss(u):
        tip=robot.fk(u)
        return np.r_[tip[:3]-wp,(rotation(tip[3:]).inv()*desired).as_rotvec()*.08,(u-x)*.003]
    fit=least_squares(loss,np.clip(x,robot.lo,robot.hi),bounds=(robot.lo,robot.hi),max_nfev=22)
    if np.linalg.norm(fit.fun[:3])>.009:raise ValueError('reach')
    return fit.x
def approach(i,j,target,arms,scale):
    meta,z=template(4,j);source=z['w'][0,:2]
    orig=grab(j);pick=grab(i)
    out=z['act'].copy()
    for k in (0,1):
        h=int(source[k,0]>0)
        a,b,_=meta['runs'][h][0];col=slice(h*7,h*7+6)
        change=(pick[k]*orig[k].inv()).as_rotvec()*scale
        end=min(len(out)-4,b+48)
        knots=np.unique(np.r_[0:len(out):6,a,b,b+6,end,len(out)-1])
        variation=[]
        for t in knots:
            factor=ramp(t/(a-18))-ramp((t-b-6)/(end-b-6))
            x=out[t,col]
            variation.append(inverse(arms[h],x,source[k],target[k],change,factor)-x if factor>0 else np.zeros(6))
        out[:,col]+=np.stack([np.interp(np.arange(len(out)),knots,v)for v in np.array(variation).T],1)
    return out
def run(i,arms):
    dst=A/'rotated'/f'4-{i}.json'
    if dst.exists():return
    m,act,q,w,_=touch(4,i)
    ref=w[0,:2]
    jpool=[j for j in range(50)if read(root(4,j)/'test.json')['stable']and read(root(4,j)/'test.json')['success']]
    valid=[j for j in jpool if np.isfinite(delta_to_template(4,j,m,ref))]
    ranked=sorted(valid,key=lambda j:delta_to_template(4,j,m,ref))
    logs=[]
    for j in ranked[:12]:
        try:cmd=approach(i,j,ref,arms,1.)
        except ValueError:
            logs.append(dict(j=j,reason='reach'));continue
        at=24;dest=20
        n=max(20,int(np.ceil(abs(act[at-1]-cmd[dest]).max()/.025)))
        replay=np.vstack([act[:at],bridge(act[at-1],cmd[dest],n),cmd[dest+1:]])
        with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):
            rec,z=play(4,i,replay,m)
        assert np.max(abs(z['w'][:at+1]-w[:at+1]))<1e-5
        held=1000*(z['w'][-1,:2,2]-ref[:,2])
        logs.append(dict(source=j,mm=held.round().tolist(),n=rec['n'],success=rec['success'],stable=rec['stable']))
        print(i,j,logs[-1],flush=True)
        if not(rec['success']and rec['stable']and rec['info_ok'] and rec['n']<=len(act)):continue
        key=f'rotated-4-{i}'
        np.savez_compressed(C/(key+'.npz'),**z)
        rec.update(key=key,task=tasks[4],cut=at,episode=i,text=m['text'],mode='grasp_in_object_frame',tag='rotated',teacher=j,
            style='recovery',control=hashlib.sha256(z['act'].tobytes()).hexdigest(),stop=rec['n'],valid=True,events=events(z['q'],4),
            trigger=m['record']['outcome'])
        write(dst,dict(row=rec,tries=logs))
        return
    write(dst,dict(row=None,tries=logs))
if __name__=='__main__':
    try:
        os.nice(7);init()
        ep=make(4,0,read(root(4,0)/'meta.json')['params'])
        arms=[Arm(ep.task.robot,side)for side in ['left','right']]
        close(ep)
        run(int(sys.argv[1]),arms);os._exit(0)
    except Exception:traceback.print_exc();os._exit(1)
