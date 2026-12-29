"""Handover 24. React after the block was visibly displaced. No future failed action past cut."""
from pathlib import Path
import os,sys,traceback,contextlib,subprocess
import semantic186 as sem
OUT=sem.H/'xremedy186'
expert='--expert' in sys.argv
folder=OUT/('retarget' if expert else 'push')
def run(kind):
    import numpy as np
    import rebuild as sim
    from sim_cpu79 import prepare_physics
    from teacher import warp
    from recovery182 import bridge
    os.nice(10)
    prepare_physics();sim.init()
    t,s=1,24
    os.environ['SIM_TWIN_TASK']=sim.tasks[t]
    row=sim.bank(t)['by_seed'][str(s)]
    with np.load(sem.H/'native186/scores/1/5/24/tape.npz')as f:
        u,st,w=f['commands'],f['states'],f['world']
    cap=OUT/'native/1-24.npz'
    with np.load(cap)as f:
        traj={k:f[k]for k in f.files}
    assert np.array_equal(st[:67],traj['states']) and np.array_equal(w[:67],traj['world'])
    cut=int(np.flatnonzero(np.linalg.norm(w[:,0,:2]-w[0,0,:2],axis=1)>.02)[0])
    assert cut==43 and st[cut,6]>.99
    def trial(scale,source=None,raw=None):
        ep=sim.make(t,s,row['episode_info'])
        task=ep.task
        task.actor_pose=True
        try:
            assert task.get_info()==row['episode_info']
            ep.env.set_task_language(row['text'])
            arm=sim.Arm(task.robot,'left')
            if expert:right=sim.Arm(task.robot,'right')
            def bind(h):
                def play(target):
                    k=h[0]+str(task.take_action_cnt)+'_'
                    assert np.array_equal(target,traj[k+'request'])
                    d=dict(status=traj[k+'status'].item())
                    if d['status']=='Success':
                        d.update(position=traj[k+'position'],velocity=traj[k+'velocity'])
                    return d
                setattr(task.robot,h+'_plan_path',play)
            bind('left');bind('right')
            trace=[sim.measure(ep)]
            for a in u[:cut]:
                task.take_action(a.copy(),action_type='ee');trace.append(sim.measure(ep))
            q,y=map(np.array,zip(*trace))
            assert np.array_equal(y[:,:2],w[:cut+1]) and np.max(abs(q-st[:cut+1,:14]))<1e-5
            def play(z):
                for a in z:
                    task.take_action(a.copy(),action_type='qpos')
                    trace.append(sim.measure(ep))
                    if task.eval_success:break
            if raw is None:
                start=st[cut,:14].copy()
                end=st[kind,:14].copy()
                first=bridge(start,end,max(10,int(np.ceil(np.abs(start-end).max()/.03))))
                play(first)
                shifted=trace[-1][1][0]-y[0,0]
                delta=np.r_[shifted[:2]*scale,0.]
                if expert:
                    from teacher import experts
                    now=trace[-1][1][:2]
                    def rank(record):
                        arr=now-record[2][:2]
                        return np.linalg.norm(arr[0])+.35*np.linalg.norm(arr[1])
                    m,z,prior=sorted(experts(1),key=rank)[source]
                    pick=m['runs'][0][0][0]-1
                    release=m['runs'][1][-1][0]-1
                    delta=now-prior[:2]
                    z[:,:6]=warp(arm,z[:,:6],18,pick-8,pick+68,delta[0]*scale)
                    if np.linalg.norm(delta[1])>.012:
                        z[:,7:13]=warp(right,z[:,7:13],release-52,release-8,len(z),delta[1])
                    off=21
                else:
                    a,qq,yy=sim.tape(t,s,*source)
                    z=a.astype(float).copy()
                    pick=int(np.flatnonzero(qq[:,6]<.5)[0])-1
                    if scale>0:z[:,:6]=warp(arm,z[:,:6],20,pick-13,pick+68,delta)
                    off=32
                blend=bridge(end,z[off],max(12,int(np.ceil(np.abs(end-z[off]).max()/.035))))
                suffix=np.vstack([blend,z[off+1:]])
                play(suffix)
                raw=np.vstack([first,suffix])
            else:
                shifted=np.zeros(3)
                play(raw)
            n=len(trace)-1
            win=bool(task.eval_success)
            q,y=map(np.array,zip(*trace))
            for _ in range(200):task.scene.step()
            rec=dict(cut=cut,source=source,back=kind,scale=scale,steps=n,ok=win,
                     stable=bool(task.check_success()),movement_mm=np.round(shifted*1000,2).tolist(),
                     peak_mm=round(1000*float((y[:,0,2]-y[0,0,2]).max()),2),
                     first_lift=int(np.argmax(y[:,0,2]-y[0,0,2]>.033)))
            if expert and source is not None and 'm' in locals():rec['expert_seed']=m['seed']
            return rec,dict(ee=u[:cut],act=raw[:n-cut],q=q,w=y,after=sim.measure(ep)[1])
        finally:sim.close(ep)
    log=[]
    for source in (range(4) if expert else [(180000,5),(177500,5),(200000,5),(177500,7)]):
        if not expert and not sem.read(sim.folder(t,s,*source)/'result.json')['success']:continue
        for scale in ((1.,) if expert else (1.,.75,0.,1.15)):
            try:r,z=trial(scale,source)
            except ValueError:continue
            log.append(r)
            if r['ok'] and r['stable']:
                check,replay=trial(scale,source,z['act'])
                if check['ok'] and check['stable'] and all(np.array_equal(z[k],replay[k])for k in z):
                    r.update(verified=True,prefix=sim.digest(z['ee']),suffix=sim.digest(z['act']))
                    np.savez_compressed(folder/f'{kind}.npz',**z)
            print(r,file=sys.__stdout__,flush=True)
            sem.save(folder/f'{kind}.json',log)
            if r.get('verified'):return
if __name__=='__main__':
    if len(sys.argv)==1 or sys.argv[1]=='--expert':
        from cpu import AP,B,cfg
        env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
        folder.mkdir(exist_ok=True)
        ps=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(k),*sys.argv[1:]],cwd=B/'rpent',env=env)for k in (27,30,33,36)]
        print([p.wait()for p in ps],flush=True)
    else:
        try:
            with open(os.devnull,'w')as log,contextlib.redirect_stdout(log):run(int(sys.argv[1]))
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
