"""One clock for both arms. Preserve contact events, and validate each tape in a fresh simulator."""
import os,time,contextlib,io,json,numpy as np,sys,gc
from pathlib import Path
H=Path(__file__).resolve().parent
def pulse(u):return u-np.sin(2*np.pi*u)/(2*np.pi)
def adjust(q,e,mode):
    from planner119 import Arm
    times=[];last=0;new={}
    ratio={'fast':dict(approach=.60,front=.60,across=.74,pull=.76,lift=.89),
           'careful':dict(pick=1.85,align=1.85,place=1.75,lift=1.2,pull=1.10),
           'swift':dict(approach=.54,front=.54,across=.66,pull=.65,lift=.84),
           'guarded':dict(pick=1.60,align=1.60,place=1.55),
           'normal':{}}[mode]
    for key,(start,stop) in sorted(e.items(),key=lambda a:a[1][0]):
        lo=start-1;n=stop-lo
        times.extend(range(last,lo))
        k=round(ratio.get(key,1)*n)
        new[key]=[len(times)+1,len(times)+k]
        if k==n:times.extend(range(lo,stop))
        else:
            u=np.arange(k)/(k-1)
            blend=min(.76,.78*(n-1)/abs(n-k))
            times.extend(lo+(n-1)*u-(n-k)*blend*np.sin(2*np.pi*u)/(2*np.pi))
        last=stop
    times=np.r_[times,np.arange(last,len(q))]
    assert min(np.diff(times))>0
    v=np.stack([np.interp(times,np.arange(len(q)),col)for col in q.T],1)
    for r in ('grab','close','release'):
        assert np.array_equal(v[new[r][0]-1:new[r][1]],q[e[r][0]-1:e[r][1]])
    return v,new,times

def high(arm,q,e,height):
    out=q.copy()
    a,b=e['lift'];c,d=e['across'];f,g=e['place']
    t=np.arange(1,len(q)+1)
    weights=pulse(np.clip((t-a)/(b-a),0,1))-pulse(np.clip((t-f)/(g-f),0,1))
    last=np.zeros(6)
    for k in np.where(weights>0)[0]:
        start=q[k,:6]
        pose=arm.fk(start);pose[2]+=height*weights[k]
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation
        R=Rotation.from_quat(np.roll(pose[3:],-1))
        def residual(x):
            p=arm.fk(x)
            r=(Rotation.from_quat(np.roll(p[3:],-1)).inv()*R).as_rotvec()
            return np.r_[p[:3]-pose[:3],r*.026,(x-start)*.004]
        fit=least_squares(residual,np.clip(start+last,arm.lo,arm.hi),bounds=(arm.lo,arm.hi),max_nfev=16)
        sol=fit.x
        if np.linalg.norm(fit.fun[:3])>.025:raise ValueError('ik '+str(k)+' '+str(np.round(fit.fun[:3],3)))
        last=sol-start
        out[k,:6]=sol
    if abs(np.diff(out[a-2:g,:6],axis=0)).max()>.30:raise ValueError('jump')
    return out,e,t-1

def run(sim,seed,q,e):
    ep=sim['restore'](seed);task=ep.task
    ee=[];objects=[];touch=sim['touched'](task,[task.object,task.cabinet])
    for n,a in enumerate(q,1):
        task.take_action(a.copy(),action_type='qpos')
        st=ep.env._robot_state(ep.sub)
        ee.append(np.r_[st['left_tcp_pose'][:3],st['right_tcp_pose'][:3]])
        objects.append(np.r_[sim['points'](task).ravel(),touch()[0,0]])
        if task.eval_success:break
    win=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    ok=bool(task.check_success());xyz=np.array(objects);left=np.array(ee)
    return dict(n=n,win=win,ok=ok,z=round(1000*float(left[e['across'][0]-1:e['across'][1],2].mean()),2),
        objz=round(1000*float(xyz[e['across'][0]-1:e['across'][1],2].mean()),2)),left,xyz
def save(h,seed,mode,out,cmd,e,clock,tcp,xyz):
    h.mkdir(exist_ok=True);p=h/f'{seed}-{mode}.npz'
    np.savez_compressed(p,commands=cmd,events=json.dumps(e),clock=clock,tcp=tcp,xyz=xyz)
def main():
    from cabinet_preview75 import api
    from planner119 import Arm
    sim=api();rows=json.loads((H/'paired136.json').read_bytes())['rows']
    d=H/'high152';d.mkdir(exist_ok=True)
    tapes=np.load(H/'retimeinput151.npz');meta=json.loads((H.parent/'train149a/mix143.json').read_bytes())['all']
    for r in rows[int(sys.argv[2])::int(sys.argv[3])]:
        i=r['episode'];seed=r['seed'];q=tapes[str(i)];e=meta[i]['events']
        status={}
        with contextlib.redirect_stdout(io.StringIO()):
            arm=Arm(sim['restore'](seed).task.robot,'left')
            for mode in ['high90','high65','high40']:
                if any(v.get('ok') and v.get('win') for v in status.values()):break
                try:
                    v,ev,t=high(arm,q,e,float(mode[4:])/1000) if mode.startswith('high') else adjust(q,e,mode)
                    a,tcp,xyz=run(sim,seed,v,ev)
                    save(d,seed,mode,a,v,ev,t,tcp,xyz);status[mode]=a
                except ValueError as exc:status[mode]=dict(error=str(exc)[:45])
                gc.collect()
        (d/f'{seed}.json').write_text(json.dumps(status))
        print(seed,{k:[v.get('n'),bool(v.get('ok')and v.get('win'))] for k,v in status.items()},flush=True)
    os._exit(0)
if __name__=='__main__':main()
