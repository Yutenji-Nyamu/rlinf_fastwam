"""Recover actual failed prefixes. Plans come only from issued commands, sensor traces and task geometry."""
from variant182 import Arm,lift,ramp,C
from select182 import events
from world182 import *
import hashlib,contextlib,traceback
from scipy.spatial.transform import Rotation
def bridge(x,y,n):
    a=ramp(np.linspace(0,1,n+1)[1:])
    return x+(y-x)*a[:,None]
def touch(t,i):
    d=root(t,i)
    r=read(d/'meta.json')
    assert not r['success'] and r['error']<1e-5
    with np.load(d/'reference.npz')as a:return r,a['act'],a['state'],a['world'],a['extra']
def align(t,meta,act,state,w,tape,arms):
    # At a recorded state where both items are lifted, place the item on the positive optical axis.
    # Use opposite translations to limit individual reach.
    n=min(len(act),440)
    ready=(w[:n,:2,2]-w[0,:2,2]>.03).all(1)&(state[:n,[6,13]]<.2).all(1)
    if not np.any(ready):return
    axis=Rotation.from_quat(np.roll(tape[:n,3:],-1,axis=1)).apply([0.,0.,-1.])
    target=tape[:n,:3]-.040*axis
    delta=target-w[:n,1]
    gap=np.linalg.norm(delta,axis=1)
    cost=np.where(ready,gap+np.arange(n)*.00005,np.inf)
    side=int(w[0,0,0]<0.)
    for tm in [int(cost.argmin()),int(np.flatnonzero(ready)[-1])]:
        if gap[tm]>.21:continue
        for frac in (.55,.85,.25):
            x=state[tm].copy();end=x.copy()
            try:
                for k in range(2):
                    p=slice(k*7,k*7+6)
                    end[p]=lift(arms[k],x[p],delta[tm]*(frac if k==side else frac-1.))
            except ValueError:continue
            nsteps=max(12,int(np.ceil(np.max(abs(x-end))/.032)))
            end[[6,13]]=0
            cmd=np.vstack([act[:tm],bridge(x,end,nsteps),np.tile(end,(8,1))])
            yield ('axis',frac,tm,cmd)
def converge(t,meta,act,state,w,tape,arms):
    # For an item still in the hand when a release is requested, align before opening.
    for side,j in ((1,0),) if t==1 else ([(int(w[0,0,0]>0),0)] if t==2 else [(0,0),(1,1)]):
        u=slice(7*side,7*side+6);z=7*side+6
        opening=np.where((state[:-1,z]<=.2)&(state[1:,z]>.2))[0]
        for at in opening:
            if w[at,j,2]<w[0,j,2]+.04:continue
            center=w[at,1,:2] if t<3 else tape[at,np.linalg.norm(tape[at,:,:2]-w[at,j,:2],axis=1).argmin(),:2]
            diff=center-w[at,j,:2]
            if not .008<np.linalg.norm(diff)<.13:continue
            for scale in (1.,.75):
                x=state[at].copy();end=x.copy()
                try:end[u]=lift(arms[side],x[u],np.r_[diff*scale,0.])
                except ValueError:continue
                end[z]=0.
                y=end.copy();y[z]=1.
                a=np.vstack([bridge(x,end,max(12,int(1+np.max(abs(x-end))/.04))),bridge(end,y,12)])
                cmd=np.vstack([act[:at],a,bridge(y,act[min(at+14,len(act)-1)],15),act[at+15:]])
                yield ('place',scale,int(at),cmd)
def initial(t,meta,act,state,w,tape,arms):
    # Re-centre one physical approach on the actual object and taper the change out after lift.
    sides=[(0,0)]if t==1 else [(int(w[0,0,0]>0),0)]if t==2 else [(0,0),(1,1)]
    for side,obj in sides:
        col=side*7;u=slice(col,col+6)
        y=act[:,col+6];idx=np.flatnonzero(y<.45)
        if not len(idx):continue
        at=int(idx[0]);low=max(1,at-28);high=min(len(y),at+55)
        if high-at<28 or at<12:continue
        if w[at:high,obj,2].max()>w[0,obj,2]+.035:continue
        target=w[max(0,at-15),obj,:3]
        ref=w[at,-2+side,:3]
        delta=target-ref
        if t==1:delta[2]=0.
        else:delta[2]=min(.005,max(-.013,delta[2]))
        if np.linalg.norm(delta)>.12:continue
        for scale in (1.,.65,1.2):
            try:fix=lift(arms[side],act[at,u],delta*scale)-act[at,u]
            except ValueError:continue
            cmd=act.copy()
            z=np.arange(low,high)
            strength=ramp((z-low+1)/max(1,at-5-low))-ramp((z-at-10)/max(1,high-at-10))
            cmd[low:high,u]+=strength[:,None]*fix
            if len(cmd)>400:cmd=cmd[:400]
            yield ('center',scale,low,cmd)
def rescue(t,i,arms):
    meta,act,state,w,extra=touch(t,i)
    log=[]
    dst=A/'field'/f'{t}-{i}.json'
    if dst.exists():return
    for fn in ([align]if t==4 else [converge,initial]):
        for style,p,at,cmd in fn(t,meta,act,state,w,extra,arms):
            assert np.array_equal(cmd[:at],act[:at])
            with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):
                rec,trace=play(t,i,cmd,meta)
            ok=bool(rec['success']and rec['stable']and rec['info_ok'] and rec['n']<=len(act)and at<rec['n'])
            log.append(dict(op=style,param=p,cut=at,valid=ok,n=rec['n']))
            if not ok:continue
            assert np.max(np.abs(trace['w'][:at+1]-w[:at+1]))<1e-5
            key=f'real-{t}-{i}'
            np.savez_compressed(C/(key+'.npz'),**trace)
            rec.update(key=key,task=tasks[t],cut=at,episode=i,text=meta['text'],mode='recovered_'+style,tag=style,
                       style='recovery',control=hashlib.sha256(trace['act'].tobytes()).hexdigest(),
                       stop=rec['n'],valid=True,events=events(trace['q'],t),trigger=meta['record']['outcome'])
            write(dst,dict(row=rec,tries=log))
            print('restored',t,i,at,rec['n'],style,flush=True)
            return
    write(dst,dict(row=None,tries=log))
    print('still open',t,i,len(log),flush=True)
def main():
    os.nice(8)
    init()
    t,k,n=map(int,sys.argv[1:4])
    ep=make(t,0,read(root(t,0)/'meta.json')['params'])
    arms=[Arm(ep.task.robot,side)for side in ['left','right']]
    close(ep)
    data=read(A/'history182.json')[t-1]['records']
    pending={r['seed']for r in data if r['outcome']!='success'and r['seed']%n==k}
    def running():
        for j in (0,1):
            pid=(A/f'actual{t}-{j}.pid').read_text().strip()
            cmd=Path('/proc')/pid/'cmdline'
            if cmd.is_file() and str(A/'prefix182.py').encode()in cmd.read_bytes():return True
        return False
    while pending:
        seen=set()
        for i in sorted(pending):
            p=root(t,i)/'meta.json'
            if not p.exists()or not (p.parent/'reference.npz').exists():continue
            r=read(p)
            if r['error']<1e-5 and not r['success']:rescue(t,i,arms)
            seen.add(i)
        if seen:pending-=seen
        elif not running():break
        else:time.sleep(12)
    print('remaining',sorted(pending),flush=True)
if __name__=='__main__':
    try:main();os._exit(0)
    except Exception:traceback.print_exc();os._exit(1)
