"""One drawer group, same eight physical simulations, optional ninth display-only scene."""
from pathlib import Path
import sys,time,os,json,threading,shutil,traceback,subprocess
from copy import copy
from unittest.mock import patch
import numpy as np
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).resolve().parent
sys.path.extend([str(here.parents[3]/'ops'),str(Path.home()/'deployment-20261130/dojo-kit-reuse56')])
import sim_trial_queue as s

def trial(folder,share):
    from robotwin.envs import vector_env
    import sim_profile_build as hook, sim_trial_twin as twin
    create=hook.create
    gate=threading.Lock()
    screen=None
    def bind(factory,args,seed,i,out,change):
        nonlocal screen
        if share and screen is None:
            p=copy(args)
            p.output=out/'display'
            screen=factory(p,seed)
        make=vector_env.class_decorator
        def wrap(*a,**kw):
            task=make(*a,**kw)
            observe=task.get_obs
            count=0
            def get(*arg,**options):
                nonlocal count
                if share:
                    with gate:
                        other=screen.task
                        def arms(t):return (t.robot.left_entity,t.robot.right_entity,t.cabinet.actor)
                        for src,dst in zip(arms(task),arms(other)):dst.set_qpos(src.get_qpos())
                        other.cabinet.actor.set_root_pose(task.cabinet.actor.get_root_pose())
                        other.object.actor.set_pose(task.object.get_pose())
                        other._update_render()
                        own=task.cameras
                        task.cameras=other.cameras
                        try:obs=observe(*arg,**options)
                        finally:task.cameras=own
                else:obs=observe(*arg,**options)
                rgb=np.stack([obs['observation'][k]['rgb'] for k in ('head_camera','left_camera','right_camera')])
                np.save(out/f'view{i}-{count}.npy',rgb)
                count+=1
                return obs
            task.get_obs=get
            return task
        with patch.object(vector_env,'class_decorator',wrap):
            return create(factory,args,seed,i,out,change)
    hook.create=bind
    if os.environ.get("SIM_PAIR_TE"):
        import size_sort_replay_trial as rt
        bank=s.read(twin.BANK)
        groups={}
        for seed in bank['seeds'][:48]:
            key=tuple(sorted(bank['by_seed'][str(seed)]['episode_info'].items()))
            groups.setdefault(key,[]).append(seed)
        seeds=max(groups.values(),key=len)
        original=rt.worker
        rt.worker=lambda folder,rank,score,unused,workers:original(folder,rank,score,seeds,workers)
        twin.run(folder,'TE','pool')
    else:twin.run(folder,'TG','setup')

def twin(root,share):
    card=6 if share else 5
    tag='display' if share else 'regular'
    path=root/'paired'/tag
    folder=path/'case'
    folder.mkdir(parents=True)
    shutil.copyfile(root.parent/'accel59/width/TG/3/group.npz',path/'group.npz')
    env=s.environment(card)
    env.update(SIM_BENCH_TRACE="1",SIM_REPLAY_SHARD="3",SIM_TWIN_TASK="put_object_cabinet")
    env['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
    start=time.monotonic()
    s.bound([s.AP,'-Bu',__file__,str(folder),tag],env,s.B/'rpent',folder/'run.log',1200,card)
    s.save(path/'wall.json',{'s':time.monotonic()-start})
    print(tag,s.read(path/'wall.json'),flush=True)

def bench(root):
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda j:twin(root,j),(False,True)))
    x,y=[root/'paired'/tag/'case' for tag in ('regular','display')]
    records=[s.read(p/'lane-0.json') for p in (x,y)]
    diff=[]
    for f in sorted(x.glob('view*.npy')):
        diff.append(np.abs(np.load(f).astype(float)-np.load(y/f.name)).mean(axis=(1,2,3)))
    report=dict(setup=[r['setup_seconds'] for r in records],total=[r['seconds'] for r in records],
        n=len(diff),mae=np.mean(diff,axis=0).tolist(),peak=np.max(diff,axis=0).tolist(),
        matches={k:sum(a[k]==b[k] for a,b in zip(*[r['episodes'] for r in records]))for k in ('state','rgb','scores','steps','actions')})
    s.save(root/'paired/summary.json',report)
    print(report,flush=True)
if __name__=='__main__':
    if len(sys.argv)==3:trial(Path(sys.argv[1]),sys.argv[2]=='display')
    else:
        try:bench(Path(sys.argv[1]))
        except Exception:traceback.print_exc()
