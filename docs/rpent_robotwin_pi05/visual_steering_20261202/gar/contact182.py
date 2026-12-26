"""Offline interventions at first contact. Frozen control and a common 9 cm diagnostic lift."""
import traceback,resource,gc
from world182 import A,M,write,init,close,np,sys,os,read
sys.path[:0]=[str(M/'round181visual'),str(M),str(M.parent/'eval174ext')]
from clearance182 import inputs,rootof,key,calibrate,orientation,fk,ARM,silhouette,tabletop_points,short_axis,Rotation
from planner119 import Arm
from vision110 import finger_joints
from fast156 import PlannerCache

def wrap(q):
    return (q+np.pi*.5)%np.pi-np.pi*.5

def modify(arm,cmd,rgb,camera,cal,mode):
    # No physics state, scene id, future pictures or contact flags here.
    out=cmd.copy()
    if mode=='original':return out,{}
    q=cmd[:,:6];p=fk(ARM,q);rot=orientation(q)
    first=int(np.flatnonzero(cmd[:,6]<.8)[0])
    hand=rot[first,:2,1]
    center=cal.locate(rgb,camera)
    cloud=tabletop_points(silhouette(rgb,cal),camera)
    ang=wrap(np.radians(short_axis(cloud))-np.arctan2(hand[1],hand[0]))
    delta=center-p[first,:2]
    shift=np.clip((.875-p[:,2])/.085,0.,1.)
    if mode in ('early_pa','early_a'):
        # Complete yaw above the object, before the open fingertips can sweep across it.
        begin=first//5
        end=int(np.flatnonzero(np.r_[p[:first,2]<.845,True])[0])
        shift=np.clip((np.arange(len(q))-begin)/max(1,end-begin),0.,1.)
    shift=shift**2*(3-2*shift)
    xyz=p.copy()
    if 'z'in mode:xyz[:,2]=np.maximum(xyz[:,2],.779)
    if 'p'in mode:xyz[:,:2]+=shift[:,None]*delta
    if 'a'in mode:rot=Rotation.from_rotvec(shift[:,None]*[0,0,ang]).as_matrix()@rot
    # Keep the other arm and both apertures as proposed. Solve from the previous accepted offset.
    prior=np.zeros(6);skipped=0
    for j in np.flatnonzero(shift>0):
        if 'p'not in mode and 'a'not in mode and xyz[j,2]==p[j,2]:continue
        pose=np.r_[xyz[j],np.roll(Rotation.from_matrix(rot[j]).as_quat(),1)]
        sol=arm.solve(pose,q[j]+prior)
        if sol is None:
            skipped+=1
            continue
        prior=sol-q[j];out[j,:6]=sol
    change=abs(np.diff(out[:,:6]-q,axis=0)).max(axis=1)>1e-8
    peaks=abs(np.diff(out[:,:6],axis=0)).max(axis=1)
    info=dict(unreachable=skipped,delta_mm=np.round(delta*1000,1).tolist(),deg=round(float(np.rad2deg(ang)),1),
          peak_rad=float(peaks.max()),modified_peak_rad=float(peaks[change].max(initial=0.)))
    return out,info

def check(sim,case,cal,mode):
    scene=rootof(case);head,_,_,cmd=inputs(scene,0)
    camera=read(scene/'initial.json')['camera']
    with np.load(scene/'executed142.npz')as old:
        issued=old['issued14'][:100].astype(float)
        n=case.get('committed',100)
        assert 0<n<=100 and len(cmd)==100 and np.max(abs(issued[:n]-cmd[:n]))<1e-6
        src=np.concatenate([issued[:n],cmd[n:].astype(float)],axis=0)
        xyz=old['object_xyz'][:n]
    ep=sim['restore'](case['seed'])
    try:
        task=ep.task;planner=PlannerCache();planner.apply(task)
        arm=Arm(task.robot,'left')
        proposal,meta=modify(arm,src,head,camera,cal,mode)
        if meta.get('unreachable',0)or meta.get('modified_peak_rad',0)>.4:return dict(mode=mode,valid=False,**meta)
        def obj():return sim['points'](task)[0].copy()
        p0=obj();traj=[]
        for j,q in enumerate(proposal):
            task.take_action(q.copy(),action_type='qpos');traj.append(obj())
        err=float(np.max(abs(np.array(traj)[:n]-xyz)))
        if mode=='original':assert err<1e-5,err
        p1=obj();width=float(finger_joints(task.robot).sum()*1000)
        fallen=bool(np.min(np.array(traj)[:,2])<p0[2]-.03)
        # Probe actual grasp. A common lift for validation only. These trials do not score whole tasks.
        final=proposal[-1];pose=arm.fk(final[:6])
        pose[2]+=.09
        top=arm.solve(pose,final[:6])
        if top is None:return dict(mode=mode,valid=False,no_lift=True,**meta)
        if not fallen:
            for u in np.linspace(0.,1.,31)[1:]:
                q=final.copy();q[:6]+=u*u*(3-2*u)*(top-final[:6])
                task.take_action(q,action_type='qpos')
            for j in range(200):task.scene.step()
        z=float((obj()[2]-p0[2])*1000)
        return dict(mode=mode,valid=True,fallen=fallen,held=bool(not fallen and z>50),
               height_mm=round(z,2),width_mm=round(width,2),moved_mm=round(float(1000*np.linalg.norm((p1-p0)[:2])),2),
               error=err if mode=='original'else None,**meta)
    finally:close(ep);gc.collect()

def main():
    from sim_cpu79 import prepare_physics
    prepare_physics()
    sim=init();cal=calibrate();v=M/'round181visual'
    cases={key(i):i for i in read(v/'scan.json')}
    rows=read(A/'alarms182.json')['problem']
    names=[r['tag']for r in rows if r['issue']in ('fall','empty_grip')]
    modes=['original','z','p','a','pa','zpa']
    if sys.argv[1]=='control':
        names=read(A/'contact-control.json');modes=['original',*sys.argv[4].split(',')]
    if sys.argv[1]in ('transfer','early'):
        from grip182 import change_axis
        projection=read(A/'projected182.json')
        names=[k for k,v in projection.items()if change_axis(v)]
        modes=['original','pa']if sys.argv[1]=='transfer'else['early_pa']
    if sys.argv[1]=='other':
        cases=read(A/'unseen182.json')['selected']
        names=sorted(cases)
        modes=['original','early_pa']
    for name in names[int(sys.argv[2])::int(sys.argv[3])]:
        case=cases[name]
        for k in modes:
            path=A/'contact-tests'/name/(k+'.json')
            if path.is_file() and (read(path)['valid'] or 'modified_peak_rad' in read(path)):continue
            r=check(sim,case,cal,k);print(name,r,flush=True)
            write(path,r)
if __name__=='__main__':
    os.nice(11);resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    try:main();os._exit(0)
    except Exception:traceback.print_exc();os._exit(1)
