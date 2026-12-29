"""Replay stored cuRobo solutions in two independent RT2 resets per case."""
from pathlib import Path
import os,sys,subprocess,json,time,contextlib
import semantic186 as sem
out=sem.H/'x186/memo186'
caps=sem.H/'xremedy186/native'

def run(rank,n):
    import numpy as np
    import rebuild as sim
    from sim_cpu79 import prepare_physics
    from memo186 import ScenePlans
    sem.np=np
    sem.sim=sim
    prepare_physics()
    sim.init()
    for p in sorted(caps.glob('*.npz'))[rank::n]:
        t,s=map(int,p.stem.split('-'))
        os.environ['SIM_TWIN_TASK']=sim.tasks[t]
        bank=sim.bank(t)['by_seed'][str(s)]
        with np.load(p) as f:cap={k:f[k] for k in f.files}
        u=np.load(sem.H/'native186/scores'/str(t)/'5'/str(s)/'tape.npz')['commands']
        tape=ScenePlans(t,s)
        def play():
            ep=sim.make(t,s,bank['episode_info'])
            task=ep.task
            task.actor_pose=True
            ep.env.set_task_language(bank['text'])
            try:
                def plan(side):
                    def get(goal):
                        tag=side[0]+str(task.take_action_cnt)+'_'
                        assert np.array_equal(goal,cap[tag+'request'])
                        val=dict(status=cap[tag+'status'].item())
                        if val['status']=='Success':
                            val.update(position=cap[tag+'position'],velocity=cap[tag+'velocity'])
                        return val
                    setattr(task.robot,side+'_plan_path',get)
                plan('left');plan('right')
                tape.bind(task,t,s)
                track=[]
                for a in u[:len(cap['states'])-1]:
                    task.take_action(a.astype(float),action_type='ee')
                    _,y=sim.measure(ep)
                    v=sim.state(ep)
                    q=np.concatenate([v[k] for k in ('qpos_target14','arm_qpos_real12','left_tcp_pose','right_tcp_pose')])
                    track.append((q,y))
                    if task.eval_success:break
                ok=bool(task.eval_success)
                for _ in range(200):task.scene.step()
                st=bool(task.check_success())
                q,y=map(np.asarray,zip(*track))
                return q,y,ok,st,sim.measure(ep)[1]
            finally:sim.close(ep)
        tic=time.time()
        a=play()
        first=dict(tape.stats)
        b=play()
        same=[np.array_equal(i,j) for i,j in zip(a,b)]
        row=dict(task=t,seed=s,n=len(a[0]),first=first,total=dict(tape.stats),match=same,elapsed=time.time()-tic)
        sem.save(out/(p.stem+'.json'),row)
        assert all(same),row

if __name__=='__main__':
    if len(sys.argv)==1:
        from cpu import AP,B,cfg
        env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
        out.mkdir(exist_ok=True)
        n=6
        jobs=[]
        for k in range(n):
            with (out/f'cpu-{k}.log').open('ab')as f:
                jobs.append(subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(k),str(n)],
                  env=env,cwd=B/'rpent',stdin=subprocess.DEVNULL,stdout=f,stderr=f))
        assert all(p.wait()==0 for p in jobs)
    else:
        run(*map(int,sys.argv[1:]))
        os._exit(0)
