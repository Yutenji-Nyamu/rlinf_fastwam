"""Derive controlled alternatives from each expert trajectory. Save only after native physics + settle."""
from world182 import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import traceback,contextlib
class Arm:
    """Forward kinematics without calling set_qpos on the live scene."""
    def __init__(self, robot, side):
        entity = getattr(robot, side + '_entity')
        joints = getattr(robot, side + '_arm_joints')
        names = [j.name for j in entity.get_active_joints()]
        ids = [names.index(j.name) for j in joints]
        self.q0 = np.asarray(entity.get_qpos(), float)[ids]
        self.lo, self.hi = np.asarray(entity.get_qlimits(), float)[ids].T
        frames = np.array([j.global_pose.to_transformation_matrix() for j in joints])
        self.anchors = frames[:, :3, 3].astype(float)
        self.axes = frames[:, :3, 0].astype(float)
        self.axes /= np.linalg.norm(self.axes, axis=1, keepdims=True)
        tcp = np.asarray(getattr(robot, 'get_' + side + '_tcp_pose')())
        self.tip = np.eye(4)
        self.tip[:3, 3] = tcp[:3]
        self.tip[:3, :3] = Rotation.from_quat(np.roll(tcp[3:], -1)).as_matrix()

    def fk(self, q):
        rotations = Rotation.from_rotvec((q - self.q0)[:, None] * self.axes).as_matrix()
        transforms = np.repeat(np.eye(4)[None], 6, axis=0)
        transforms[:, :3, :3] = rotations
        transforms[:, :3, 3] = self.anchors - np.einsum('ijk,ik->ij', rotations, self.anchors)
        m = self.tip
        for node in transforms[::-1]:
            m = node @ m
        return np.r_[m[:3, 3], np.roll(Rotation.from_matrix(m[:3, :3]).as_quat(), 1)]


C=A/'candidate'
def ramp(x):return .5-.5*np.cos(np.pi*np.clip(x,0.,1.))
def pulse(t,a,c,b):return ramp((t-a)/(c-a))-ramp((t-c)/(b-c))
def transfer(meta):
    t=meta['t'];r=meta['runs']
    l=0 if t!=2 or len(r[0])==2 else 1
    a=r[l][0][1]+3
    b={1:r[1][0][0]-27,2:r[l][-1][0]-6,3:r[0][-1][0]-5,4:meta['n']-25}[t]
    c=round(a+(b-a)*(.58 if t!=4 else .52))
    hands=[l]if t in (1,2)else [0,1]
    assert a+10<c<b-10,(meta,a,c,b)
    return a,c,b,hands
def tick(meta,mode,scale):
    n=meta['n'];speed=np.ones(n);mask=np.zeros(n,bool);safety=np.zeros(n,bool)
    for side in meta['runs']:
        for a,b,d in side:
            mask[max(0,a-20):a-1]=True
            safety[max(0,a-21):b+6]=True
            mask[a-1:b]=False
    if mode=='fast':speed[~safety]=1-.31*scale
    else:speed[mask]=1+.72*scale
    # Keep contact timestamps exact in each constant-speed region.
    edges=np.r_[0,np.flatnonzero(np.diff(speed))+1,n];clock=[0.]
    for a,b in zip(edges[:-1],edges[1:]):
        k=max(1,round((b-a)*speed[a]))
        u=np.arange(1,k+1)/k
        clock.extend(a+(b-a)*u-(b-a-k)*.75*np.sin(2*np.pi*u)/(2*np.pi))
    return np.asarray(clock)
def lift(arm,x,delta):
    p=arm.fk(x);R=Rotation.from_quat(np.roll(p[3:],-1))
    def loss(u):
        y=arm.fk(u)
        r=(Rotation.from_quat(np.roll(y[3:],-1)).inv()*R).as_rotvec()
        return np.r_[y[:3]-p[:3]-delta,r*.07,(u-x)*.004]
    fit=least_squares(loss,np.clip(x,arm.lo,arm.hi),bounds=(arm.lo,arm.hi),max_nfev=16)
    if np.linalg.norm(fit.fun[:3])>.012:raise ValueError('unreachable')
    return fit.x
def resample(q,clock):
    return np.stack([np.interp(clock,np.arange(len(q)),x) for x in q.T],1)
def change(meta,mode,scale,raw,arms):
    t=meta['t'];i=meta['episode'];n=len(raw)-1
    runs=meta['runs'];axis=np.arange(n+1,dtype=float);out=raw.copy()
    detail=dict(role=mode,col=None,goal=None,cut=0,common=0)
    if mode in ('fast','careful'):
        out=resample(raw,tick(meta,mode,scale))
    elif mode in ('lift_high','altitude','detour'):
        a,c,b,hands=transfer(meta)
        if mode=='detour':hands=hands[-1:]
        height=.047 if mode=='lift_high'else .035
        for side in hands:
            cols=slice(7*side,7*side+6)
            dz=np.array([0.,-.039,0.]) if mode=='detour' else np.array([0.,0.,height])
            ids=sorted(set([*range(a,b,3),b,c]))
            def point(k):
                if k in (a,b):return np.zeros(6)
                return lift(arms[side],raw[k,cols],dz*scale*pulse(k,a,c,b))-raw[k,cols]
            dx=np.array([point(j)for j in ids])
            out[:,cols]+=np.stack([np.interp(axis,ids,col)for col in dx.T],1)
        detail.update(col=7*hands[0],goal=c,common=a)
    elif mode in ('wrist','receive'):
        side=(1 if t==1 else 1-(len(runs[1])==2))if mode=='receive'else int(t==2 and len(runs[1])==2)
        close=runs[side][0][0]
        a=max(0,close-51)
        c=close-20
        b=close-2
        assert a<c<b
        out[:,7*side+5]+=np.deg2rad(13*scale)*pulse(axis,a,c,b)
        detail.update(col=7*side,goal=c,common=a)
    elif mode=='reverse':
        assert t==3
        start=runs[1][0][1];lo=runs[0][1][0];hi=runs[1][1][0]
        x=start+round(.34*(lo-start))
        # Right is holding in free space. Remove only its stationary interval.
        s=np.max(abs(np.diff(raw[:,7:13],axis=0)),axis=1)
        quiet=np.flatnonzero(s[start+12:hi-15]<.00015)+start+12
        if not len(quiet):raise ValueError('no wait')
        q=max(np.split(quiet,np.where(np.diff(quiet)!=1)[0]+1),key=len)
        if len(q)<15:raise ValueError('short wait')
        ldelay=round((hi-lo-len(q)+36)*scale)
        L=np.r_[np.arange(x),np.full(ldelay,x),np.arange(x,n+1)]
        R=np.delete(np.arange(n+1),q)
        R=np.pad(R,(0,len(L)-len(R)),mode='edge')
        out=np.c_[raw[L,:7],raw[R,7:]]
        detail.update(col=7,goal=int(hi-len(q)-1),common=min(x,int(q[0]-1)))
    elif mode in ('tea_first','scanner_first'):
        assert t==4
        side=int(meta['params']['{a}']=='right') ^ int(mode=='scanner_first')
        delay=round(33*scale)
        out=np.zeros((n+1+delay,14))
        for arm in (0,1):
            cols=slice(arm*7,arm*7+7);j=0 if arm==side else delay
            out[:,cols]=raw[np.clip(np.arange(len(out))-j,0,n),cols]
        detail.update(col=7*side,goal=runs[side][0][0]-1)
    elif mode in ('early_close','missed_close','second_try'):
        side=(int(t==2 and len(runs[1])==2) if mode!='second_try'else 1)
        a,b,d=runs[side][0];cut=a-1
        lo=max(6,cut-round(15*scale));hi=b
        if mode=='early_close':
            p=raw[:lo+1].copy()
            grasp=np.repeat(p[-1:],b-a+1,axis=0)
            grasp[:,7*side+6]=np.linspace(1,0,len(grasp))
            out=np.concatenate((p,grasp,grasp[::-1],raw[lo+1:]))
            detail.update(cut=len(p)+len(grasp)-1,col=7*side+6,goal=len(p)+2*len(grasp)-1)
        else:
            # Miss the closure. Lift slightly while open, retract, align and try again.
            seq=np.r_[np.arange(cut+1),np.arange(cut-1,lo-1,-1),np.arange(lo+1,n+1)]
            out=raw[seq]
            detail.update(cut=cut+4,col=7*side,goal=2*(cut-lo)+cut-1)
    else:raise KeyError(mode)
    assert np.isfinite(out).all()
    if np.amax(abs(np.diff(out[:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0)))>max(.245,np.amax(abs(np.diff(raw,axis=0)))+.065):raise ValueError('jump')
    return out[1:],detail
def test(t,i,mode,scale,arms):
    meta=read(root(t,i)/'meta.json');key=f'{t}-{i:02}-{mode}-{scale:+.2f}'
    dest=C/(key+'.json')
    if dest.is_file():return read(dest)
    raw=np.load(root(t,i)/'q.npy').astype(float)
    base=dict(key=key,mode=mode,scale=scale,i=i,t=t,seed=meta['seed'],valid=False)
    try:
        cmd,detail=change(meta,mode,scale,raw,arms)
    except ValueError as ex:
        row=dict(base,error=str(ex));write(dest,row);return row
    info,y=play(t,i,cmd)
    row={**base,**detail,**info}
    row['valid']=bool(row['success'] and row['stable']and row['info_ok'])
    if row.get('goal') and row['goal']>row['n']:row['valid']=False
    if row['valid']:
        if mode=='reverse':
            l,r=[np.where(y['q'][:,j]<.2)[0][-1]for j in (6,13)]
            row['release_L_minus_R']=int(l-r);row['valid']=bool(l-r>=12)
        if mode in ('lift_high','altitude','detour','wrist','receive'):
            a=detail['goal'];col=detail['col']
            diff=y['act'][a-1,col:col+6]-raw[a,col:col+6]
            row['delta_deg']=round(float(np.rad2deg(max(abs(diff)))),2)
            ref=root(t,i)/'base.npz'
            if ref.is_file():
                z=np.load(ref)['w'];j={1:0,2:0,3:0,4:1}[t]
                if a<len(z):
                    row['dz_mm']=round(float((y['w'][a,j,2]-z[a,j,2])*1000),1)
                    if mode=='lift_high'and row['dz_mm']<17:row['valid']=False
    if row['valid']:
        C.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(C/(key+'.npz'),**y)
    write(dest,row)
    return row
def main():
    C.mkdir(exist_ok=True);init()
    t=int(sys.argv[1]); i=0
    meta=read(root(t,i)/'meta.json')
    ep=make(t,meta['seed'],meta['params'])
    arms=[Arm(ep.task.robot,side)for side in ['left','right']]
    close(ep)
    for chunk in sys.argv[2:]:
        i,mode,scale=chunk.split(':')
        with open(os.devnull,'w')as f,contextlib.redirect_stdout(f):
            row=test(t,int(i),mode,float(scale),arms)
        print(row['key'],row.get('n'),row['valid'],row.get('dz_mm'),row.get('error'),flush=True)
if __name__=='__main__':
    try:main();os._exit(0)
    except BaseException:traceback.print_exc();os._exit(1)
