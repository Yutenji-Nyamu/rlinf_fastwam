"""Native CPU forecasts on four tasks. Current and proposed states only, no trajectory lookup."""
from world182 import *
from scipy.spatial.transform import Rotation
import subprocess,select,traceback
G=M.parent
sys.path[:0]=[str(G/'eval182ext'),str(M),str(G/'native141')]
def tune(task,planner):
    # 'paired' eliminates repeated force computations. 'both' would replace the task's score by a drawer-only rule.
    from sim_cpu79 import attach
    from sim_control110 import install
    robot=task.robot
    install(robot)
    normal=robot._entity_qf
    attach(task,'paired',False)
    effective=robot._entity_qf
    robot._entity_qf=normal
    take=task.take_action
    def move(*args,**kwargs):
        robot._entity_qf=effective
        try:return take(*args,**kwargs)
        finally:robot._entity_qf=normal
    task.take_action=move
    for side in ['left','right']:planner.wrap(getattr(robot,side+'_mplib_planner'),side)
def activate(task,planner):
    # The periodic callback inside the native controller marks the *end* of a physics tick.
    # Keep it for reuse only inside that tick. Still call the original render for every image.
    native=task._update_render
    task._update_render=lambda:None
    try:
        tune(task,planner)
        return task._update_render
    finally:
        task._update_render=native

class Forecast:
    def __init__(self):
        from fast156 import PlannerCache
        self.planner=PlannerCache()
        self.ep=None;self.identity=None;self.prefix=np.empty((0,14))
    def clear(self):
        if self.ep:close(self.ep)
        self.ep=None;self.identity=None;gc.collect()
    def roll(self,t,seed,params,past,here,proposal):
        identity=(t,seed)
        if self.identity!=identity or not np.array_equal(past,self.prefix):
            self.clear()
            self.ep=make(t,seed,params)
            self.identity=identity
            assert self.ep.task.get_info()==params
            tune(self.ep.task,self.planner)
            _,self.origin=world(self.ep)
            for v in past:self.ep.task.take_action(v.copy(),action_type='qpos')
        result=measure(self.ep,seed,past,here,proposal,self.origin)
        self.prefix=np.vstack([past,proposal[:len(result.w)]])
        return result

def measure(ep,seed,past,here,proposal,origin,step=None):
    t=ep.t;task=ep.task
    q0,x=world(ep)
    err=float(np.max(abs(x-here)))
    if err>=1e-5:raise ValueError(('forecast prefix drift',seed,len(past),err))
    q=[];w=[];ref=[]
    for u in proposal:
        task.take_action(u.copy(),action_type='qpos')
        a,b=world(ep);q.append(a);w.append(b)
        if t==3:ref.append([task.plasticbox.get_functional_point(k)[:3]for k in range(2)])
        if t==4:ref.append(task.scanner.get_functional_point(0))
        if step is not None:step(ep)
        if task.eval_success:break
    # Use the native 3-D distance, including a can perched on the rim. The task's
    # final success check also requires contact, elevation and orientation.
    near_basket=bool(t==2 and np.abs(w[-1][0]-w[-1][1]).sum()<.15 and w[-1][0,2]>origin[0,2])
    return SimpleNamespace(t=t,seed=seed,ok=bool(task.eval_success),q=np.array(q),w=np.array(w),near_basket=near_basket,
           ref=np.asarray(ref),start=q0,here=here,origin=origin,error=err)
def lifts(r):
    return (r.w[:,:2,2].max(0)-r.origin[:2,2])>.033
def value(r):
    # Lexicographic only at native success. Remaining terms describe progress during the proposed motion.
    if r.ok:return 1000.
    z=r.origin[:,2]-r.w[-1,:,2]
    if (z[:2]>.07).any():return -10.
    x=r.w[-1];t=r.t
    carried=(z[:2]<-.025)
    if t==1:
        return float(2*carried[0]+(x[0,0]>.02)-np.linalg.norm(x[0,:2]-x[1,:2]))
    if t==2:
        return float(carried.sum()+r.near_basket-np.linalg.norm(x[0,:2]-x[1,:2]))
    if t==3:
        offset=np.linalg.norm(x[:2,None,:2]-r.ref[-1,None,:,:2],axis=-1).min(1)
        return float(2*(offset<.04).sum()+carried.sum()-offset.sum())
    return float(np.sum(carried)-min(1.,np.linalg.norm(axis_error(r.ref[-1],x[1]))))
def axis_error(ray,item):
    axis=Rotation.from_quat(np.roll(ray[3:],-1)).apply([0.,0.,-1.])
    return ray[:3]-.04*axis-item
def target(slot,col,x,why):
    return dict(role=why,slot=int(slot),offset=int(col),values=np.atleast_1d(x).astype(float).tolist())
def recommend(r,arms):
    from variant182 import lift
    if r.ok:return []
    n=len(r.q);t=r.t
    def pose(i,k,delta,role):
        j=7*k
        if not .008<np.linalg.norm(delta)<.12:return []
        try:x=lift(arms[k],r.q[i,j:j+6],delta)
        except ValueError:return []
        return [target(i+1,j,x,role)]
    if t==4:
        candidates=np.flatnonzero(((r.w[:,:2,2]-r.origin[:2,2])>.025).all(1)&(r.q[:,[6,13]]<.2).all(1))
        if len(candidates):
            idx=min(candidates,key=lambda k:np.linalg.norm(axis_error(r.ref[k],r.w[k,1])))
            d=axis_error(r.ref[idx],r.w[idx,1]);side=int(r.origin[0,0]>0)
            # A scanner still closing on its target at the window boundary can finish on the next observation.
            if idx>=n-3 and idx>=8 and np.linalg.norm(axis_error(r.ref[idx-8],r.w[idx-8,1]))>np.linalg.norm(d)+.01:
                return []
            return pose(idx,side,-.5*d,'aim')+pose(idx,1-side,.5*d,'present')
    pairs=([(0,0),(1,0)] if t==1 else [(int(r.origin[0,0]>0),0)]if t==2 else [(0,0),(1,1)]if t==3
           else [(int(r.origin[0,0]>0),0),(int(r.origin[1,0]>0),1)])
    goals=[]
    for hand,j in pairs:
        bit=7*hand+6
        u=np.r_[r.start[bit],r.q[:,bit]]
        closes=np.flatnonzero((u[:-1]>.45)&(u[1:]<=.45))
        if len(closes) and t==1 and hand==1:
            i=int(closes[0])
            if r.w[i,0,2]>r.origin[0,2]+.033:
                # The receiving fingers need the block's lateral centre, not its centre height.
                goals+=pose(i,hand,np.r_[r.w[i,0,:2]-r.w[i,-1,:2],0.],'receive')
        elif len(closes):
            i=int(closes[0])
            if n-i>=24 and r.w[i:i+48,j,2].max()<r.origin[j,2]+.033:
                delta=r.w[max(0,i-16),j]-r.w[i,-2+hand]
                delta[2]=0 if t==1 else np.clip(delta[2],-.013,.005)
                pick=pose(i,hand,delta,'center_pick')
                goals+=pick
                if pick:goals.append(target(min(n,i+14),bit,0.,'grasp'))
        if t==4 or (t==1 and hand==0):continue
        opens=np.flatnonzero((u[:-1]<.20)&(u[1:]>=.20))
        if not len(opens):continue
        i=int(opens[0]);obj=r.w[i,j]
        if obj[2]<r.origin[j,2]+.025:continue
        if t==2:
            settling=n-i<24 and r.w[-1,j,2]>r.origin[j,2]
            if r.near_basket or settling:continue
        if t==3:center=min(r.ref[i],key=lambda x:np.linalg.norm(x[:2]-obj[:2]))[:2]
        else:center=r.w[i,1,:2]
        diff=center-obj[:2]
        goals+=pose(i,hand,np.r_[diff,0.],'center_place')
        if np.linalg.norm(diff)<.030 and u[i+1:].max()<.82:
            goals.append(target(min(n,i+18),bit,1.,'open'))
    used=set();clean=[]
    for item in goals:
        pos=item['slot'],item['offset']
        if pos not in used:clean.append(item)
        used.add(pos)
    return clean[:4]
def decision(ep,result,advice):
    from variant182 import Arm
    if advice and not result.ok:
        arms=[Arm(ep.task.robot,s)for s in ('left','right')]
        goals=recommend(result,arms)
    else:goals=[]
    return dict(quality=value(result),success=result.ok,goals=goals,error_mm=result.error*1000)

def serve():
    pipe=os.fdopen(os.dup(1),'w',buffering=1)
    with open(os.devnull,'w')as null:os.dup2(null.fileno(),1)
    from vulkan182 import init_sapien
    init_sapien()
    from sim_cpu79 import prepare_physics
    prepare_physics()
    init()
    engine=Forecast()
    for line in sys.stdin:
        try:
            r=json.loads(line)
            result=engine.roll(r['t'],r['seed'],r['params'],np.asarray(r['past'],float).reshape(-1,14),
                 np.array(r['here'],float),np.asarray(r['plan'],float))
            reply=decision(engine.ep,result,r['advice'])
        except Exception:
            traceback.print_exc()
            reply=dict(failure=traceback.format_exc()[-400:])
        print(json.dumps(reply,allow_nan=False),file=pipe)
    os._exit(0)
class Link:
    def __init__(self,t):
        from cabinet_collect113 import cpu_env
        env=cpu_env()
        env.update(SIM_TWIN_TASK=tasks[t],PYTHONPATH=os.pathsep.join([str(A),str(G/'eval182ext'),str(G/'native141'),str(M),env['PYTHONPATH']]))
        self.p=subprocess.Popen([sys.executable,'-Bu',__file__],env=env,cwd=G.parents[2]/'rpent',stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def check(self,ep,past,plan,advice):
        q,here=world(ep)
        request=dict(t=ep.t,seed=ep.seed,params=ep.params,here=here.tolist(),past=np.asarray(past).tolist(),
                     plan=plan[:ep.limit-ep.step].tolist(),advice=advice)
        print(json.dumps(request,allow_nan=False),file=self.p.stdin,flush=True)
        if not select.select([self.p.stdout],[],[],300)[0]:raise TimeoutError('CPU forecast')
        reply=json.loads(self.p.stdout.readline())
        if 'failure' in reply:raise RuntimeError(reply['failure'])
        return reply
    def close(self):
        self.p.stdin.close()
        try:self.p.wait(timeout=15)
        except subprocess.TimeoutExpired:self.p.terminate();self.p.wait()
if __name__=='__main__':serve()
