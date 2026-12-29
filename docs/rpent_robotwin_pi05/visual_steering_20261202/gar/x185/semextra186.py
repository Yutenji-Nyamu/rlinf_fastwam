"""Isolated privileged CPU tests for the cases left by semfinal186. Does not modify training data."""
import argparse,contextlib,os,sys,subprocess,traceback
from pathlib import Path
import semfinal186 as base
from semfinal186 import se

OUT=se.H/'semextra186'
CASES=[(2,i) for i in (109,85,134,52,106,221,103,254,191,77,242)]+[(0,877),(1,24),(1,34),(1,78),(3,151)]


def scene(t,s,arms,points):
    p=se.OUT/f'{t}-{s}.json' if t else base.alt.OUT/'0-877/result.json'
    a=se.read(p)
    row,raw,w,route=base.get_route(a,arms)
    marks=se.marks(raw,t)
    for (hand,j,k),label in list(marks.items()):
        if j==2 and label in ('grasp','release'):
            for i in (0,1):marks[hand,i,k]=label+'_end'
    for _ in range(points):
        if not base.add(route,marks):break
    return a,row,raw,w,route,marks


def spatial(t,task,h,w):
    if t==0:
        return w[0],w[1]
    if t==1:
        return task.box.get_functional_point(0,'pose').p,task.target_box.get_functional_point(1,'pose').p
    if t==2:
        target=task.basket
        item=w[0]
    if t==3:
        target=task.plasticbox
        item=w[h]
    pts=[target.get_functional_point(i)[:3] for i in (0,1)]
    nearest=min(pts,key=lambda p:np.linalg.norm(p[:2]-item[:2]))
    return item,nearest


def try_scene(t,s,arms,points,speed,feedback,amount=0.,custom=None,source=None):
    a,row,raw,w,route,marks=(source or scene)(t,s,arms,points)
    if custom:custom(t,s,route,marks)
    n0=len(raw)-1
    times=lambda k:int(round(k*speed))
    y=np.zeros((times(n0)+1,2,8))
    y[0]=route[0]
    for h,j,k in marks:y[times(k),h]=route[k,h]
    y=se.interp(y,{(h,j,times(k)):label for (h,j,k),label in marks.items()})
    end=len(y)-1
    events=sorted((times(k),h,label)for (h,j,k),label in marks.items()
                  if j==2 and label in ('grasp','before_release','release'))
    rec=dict(t=t,seed=s,source=a['source'],source_hash=a['source_hash'],n0=n0,
             guides=len({(h,k,j==2)for h,j,k in marks}),targets=se.describe(route,marks),
             speed=speed,points=points,feedback=feedback,events=[],edits=[],amount=amount)
    sim=se.sim
    ep=sim.make(t,s,row['episode_info'])
    try:
        task=ep.task
        assert task.get_info()==row['episode_info']
        ep.env.set_task_language(row['text'])
        q,start=sim.measure(ep)
        rec['error']=float(abs(start-w[0]).max())
        assert rec['error']<=1e-5
        cmd=[]
        trace=[start]
        def feed(segment):
            nonlocal q
            if not len(segment) or task.eval_success:return
            controls,_=se.arm183.project(arms,q,segment,pad=0.)
            for u in controls:
                if task.eval_success or len(cmd)>=task.step_lim:break
                task.take_action(np.array(u,float),action_type='qpos')
                q,pos=sim.measure(ep)
                cmd.append(u.copy())
                trace.append(pos)
        def hold(k,num):
            feed(np.tile(y[k],(num,1,1)))
        def move(k,h,offset,kind):
            if task.eval_success or np.linalg.norm(offset)<.001:return
            count=max(6,int(np.ceil(np.linalg.norm(offset)/.003)))
            rec['edits'].append(dict(name=kind,arm=h,at=len(cmd),shift_mm=(1000*offset).tolist()))
            ext=np.tile(y[k],(count,1,1))
            ext[:,h,:3]+=np.linspace(0,1,count+1)[1:,None]*offset
            feed(ext)
            # Preserve the correction through release, then ease back to the previous plan.
            scale=np.interp(np.arange(k,end+1)-k,[0,25,48],[1.,1.,0.])
            y[k:,h,:3]+=scale[:,None]*offset
            hold(k,4)
        last=0
        for k,h,event in events:
            feed(y[last+1:k+1])
            last=k
            if task.eval_success:break
            own,goal=spatial(t,task,h,trace[-1])
            diff=goal-own
            rec['events'].append(dict(name=event,hand=h,k=k,at=len(cmd),diff_mm=(1000*diff).tolist(),
                  dz_mm=(1000*(trace[-1][:-2,2]-start[:-2,2])).tolist()))
            if event=='before_release' and feedback and (t!=1 or h==1):
                if .004<np.linalg.norm(diff[:2])<.15 and own[2]>start[0,2]+.025:
                    move(k,h,np.r_[diff[:2]*.8,0.],'center')
            if feedback and event=='grasp':hold(k,6)
        feed(y[last+1:])
        if not task.eval_success:hold(end,8)
        if t==2 and not task.eval_success:
            h=int(start[0,0]<0)
            dist=float(np.abs(trace[-1][0]-trace[-1][1]).sum())
            rec['prior_gap_m']=dist
            if feedback and q[7*h+6]<.5 and dist<.15:
                move(end,h,np.array([0.,0.,.025]),'lift')
                hold(end,8)
        passed=bool(task.eval_success)
        if passed:
            for _ in range(200):task.scene.step()
        settled=bool(passed and task.check_success())
        seq=np.asarray(trace)
        rec.update(ok=passed,stable=settled,n=len(cmd),sha=se.digest(np.array(cmd)),step_limit=int(task.step_lim),
                   lift_mm=(1000*(seq[:,:-2,2]-start[:-2,2]).max(0)).tolist(),
                   final_mm=(1000*(seq[-1,:-2,:]-start[:-2,:])).tolist())
        if settled:
            folder=OUT/'actions'
            folder.mkdir(exist_ok=True,parents=True)
            np.save(folder/(rec['sha']+'.npy'),np.array(cmd))
        return rec
    finally:
        sim.close(ep)


def worker(jobs,args,runner=None):
    global np
    import numpy as np
    import rebuild,arm183
    from scipy.spatial.transform import Rotation,Slerp
    from sim_cpu79 import prepare_physics
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get('VK_DRIVER_FILES')=='/dev/null'
    base.np=se.np=np
    se.sim,se.arm183,se.Rotation,se.Slerp=rebuild,arm183,Rotation,Slerp
    os.nice(10)
    prepare_physics()
    rebuild.init()
    arms=arm183.load(se.H/'x185/kinematics.npz')
    errors=0
    for t,s in jobs:
        dest=OUT/args.tag/f'{t}-{s}.json'
        if dest.is_file():continue
        try:
            with open(os.devnull,'w') as log,contextlib.redirect_stdout(log):
                if runner:z=runner(t,s,arms,args)
                else:z=try_scene(t,s,arms,args.points,args.speed,not args.open_loop,args.amount)
            se.save(dest,z)
            print(dest.name,z.get('ok'),z.get('stable'),z.get('n'),flush=True)
        except Exception:
            traceback.print_exc()
            errors+=1
    return int(bool(errors))


def main(entry,runner=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',required=True)
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--lane',type=int)
    p.add_argument('--points',type=int,default=8)
    p.add_argument('--speed',type=float,default=1.)
    p.add_argument('--amount',type=float,default=0.)
    p.add_argument('--case',type=int,nargs=2,action='append')
    p.add_argument('--open-loop',action='store_true')
    args=p.parse_args()
    pairs=list(map(tuple,args.case or CASES))
    assert __debug__ and args.tag.isalnum() and 1<=args.jobs<=16 and set(pairs)<=set(CASES)
    assert 0<=args.points<=16 and 1.<=args.speed<=1.8
    jobs=min(args.jobs,len(pairs))
    if args.lane is not None:
        try:os._exit(worker(pairs[args.lane::jobs],args,runner))
        except BaseException:
            traceback.print_exc()
            os._exit(1)
    from cpu import AP,B,cfg
    env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    procs=[subprocess.Popen([AP,'-Bu',str(Path(entry).resolve()),*sys.argv[1:],'--lane',str(i)],
                            cwd=B/'rpent',env=env)for i in range(jobs)]
    sys.exit(int(any([p.wait() for p in procs])))


if __name__=='__main__':main(__file__)
