"""Paired CPU physics A/B for the drawer. Same solver, controls, contacts and every score tick."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, os, resource, subprocess, sys, time
from pathlib import Path
import numpy as np


def save(path, value):
    other = path.with_suffix('.part')
    other.write_text(json.dumps(value, indent=2))
    other.replace(path)


def wait_for(targets, until, children=()):
    while not all(t.is_file() for t in targets):
        if any(p.poll() not in (None, 0) for p in children):
            raise RuntimeError('see worker logs')
        if time.monotonic() > until:
            raise TimeoutError(targets)
        time.sleep(.03)


def attach(task, mode, profile):
    from sim_drawer_gate78 import make_check
    if mode in ('gate', 'both', 'profile'):
        task.check_success = make_check(task)
    original = task.check_success
    forces = task.robot._entity_qf
    sync = task._update_render
    counts, wall, cpu = Counter(), Counter(), Counter()
    seen = set()
    key = hashlib.sha256()

    def update():
        if seen:
            seen.clear()
            counts['ticks'] += 1
            if mode in ('both','paired','profile'):
                return
        return sync()

    def passive(entity):
        if id(entity) in seen and mode in ('both','paired','profile'):
            return
        seen.add(id(entity))
        counts['passive'] += 1
        return forces(entity)

    def check():
        result=original()
        counts['scores'] += 1
        key.update(b'1' if result else b'0')
        return result

    def timed(fn,name):
        def call(*args,**kwargs):
            a=time.perf_counter()
            b=time.thread_time()
            try:
                return fn(*args,**kwargs)
            finally:
                cpu[name] += time.thread_time()-b
                wall[name] += time.perf_counter()-a
        return call if profile else fn

    task.robot._entity_qf = passive
    task._update_render = update
    task.check_success = timed(check,'check')
    for side in ('left','right'):
        m=getattr(task.robot,side+'_mplib_planner')
        m.TOPP=timed(m.TOPP,'planner')
    for name in ('set_arm_joints','set_gripper'):
        setattr(task.robot,name,timed(getattr(task.robot,name),name))
    return counts,wall,cpu,key


def worker(folder,idx,n,lanes,planners,horizon,modes,offset):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,resource.getrlimit(resource.RLIMIT_NOFILE)[1]),resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
    from cabinet_release75 import api, action_plan
    from size_cpu_planner import attach as pool_attach, STATS
    sim=api()
    data=sim['EVALUATION']/'cabinet-placement75-route-only-44500-cabinet-train-origin192-v1/formal/A'
    seeds=sim['read'](sim['B']/'public/cabinet-train-origin192-v1.json')['seeds'][offset:offset+n][idx::lanes]
    source={}
    for s in seeds:
        case=data/f'seed-{s}'
        with np.load(case/'scorer.npz') as f:
            reference=f['step_xyz_tcp_grip_qpos'][:,1:7]
        source[s]=(action_plan(case)[:horizon].astype(np.float64),reference[:horizon],sim['read'](case/'result.json')['native_success'],len(reference))
    primary={}
    for r,mode in enumerate(modes):
        clock=time.monotonic()
        episodes=[sim['restore'](s) for s in seeds]
        if planners:
            pool=pool_attach(episodes,planners)
        def run(t):
            i,seed=t
            ep=episodes[i]
            task=ep.task
            cmds,reference,won,length=source[seed]
            counts,wall,cpu,key=attach(task,mode,i==0)
            start=time.perf_counter()
            th=time.thread_time()
            act=[]
            for j,cmd in enumerate(cmds):
                task.take_action(cmd,action_type='qpos')
                state=ep.env._robot_state(ep.sub)
                act.append(sim['points'](task).ravel().copy())
                for arm in (task.robot.left_entity,task.robot.right_entity):
                    key.update(arm.get_qpos().tobytes())
                    key.update(arm.get_qvel().tobytes())
                key.update(np.asarray(state['qpos_target14']).tobytes())
                key.update(task.object.get_pose().q.tobytes())
                if task.eval_success:break
            elapsed=time.perf_counter()-start
            on_cpu=time.thread_time()-th
            diff=float(abs(np.asarray(act)-reference).max())
            assert not diff and len(cmds)==len(act),(seed,diff)
            assert bool(task.eval_success)==(won and length<=horizon)
            assert counts['scores']==counts['ticks']>0
            row=dict(seed=seed,ticks=counts['ticks'],acts=len(act),ok=bool(task.eval_success),digest=key.hexdigest())
            if seed in primary:
                assert primary[seed]==row, (seed,mode)
            else:primary[seed]=row.copy()
            return dict(**row,forces=counts['passive'],elapsed=elapsed,on_cpu=on_cpu,wall=wall,cpu=cpu)
        save(folder/f'ready-{r}-{idx}.json',dict(time=time.monotonic(),load=time.monotonic()-clock))
        wait_for([folder/f'go-{r}'],time.monotonic()+480)
        tic=time.monotonic()
        begin=time.process_time()
        with ThreadPoolExecutor(len(seeds))as executor:
            records=list(executor.map(run,enumerate(seeds)))
        end=time.monotonic()
        if planners:
            assert STATS['calls']>0 and not STATS['fallbacks']
            pool.shutdown()
        save(folder/f'worker-{r}-{idx}.json',dict(mode=mode,start=tic,end=end,wall=end-tic,cpu=time.process_time()-begin,rows=records,
                pss_mib=pss(),rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
        for ep in episodes:ep.env.offload(clear_cache=True)
    sys.stdout.flush()
    os._exit(0)


def prepare_physics():
    """Drawer evaluation uses RGB and TOPP only. Keep point clouds and cuRobo out of CPU workers."""
    import importlib.util,types,sys
    from pathlib import Path
    if 'open3d' not in sys.modules:
        sys.modules['open3d']=types.ModuleType("open3d")
    target='robotwin.envs.robot.planner'
    if target in sys.modules:return
    import ast
    root=Path(importlib.util.find_spec('robotwin').origin).resolve().parent
    p=root/'envs/robot/planner.py'
    tree=ast.parse(p.read_text())
    wanted=[node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom)) or isinstance(node,ast.ClassDef) and node.name in ('MplibPlanner','MplibWrapperPlanner')]
    module=types.ModuleType(target)
    module.__file__=str(p)
    module.__package__=target.rsplit('.',1)[0]
    exec(compile(ast.Module(body=wanted,type_ignores=[]),str(p),'exec'),module.__dict__)
    class UnusedPlanner:
        def __init__(self,*a,**kw):raise RuntimeError('unavailable expert planner in CPU replica')
    module.CuroboPlanner=UnusedPlanner
    sys.modules[target]=module


class CpuWorker:
    """Fork after importing modules, before creating any scene, thread, device or socket."""
    def __init__(self,log,args):
        import multiprocessing
        self.p=multiprocessing.get_context('fork').Process(target=self.start,args=(log.fileno(),args))
        self.p.start()

    @staticmethod
    def start(logfd,args):
        os.dup2(logfd,1)
        os.dup2(logfd,2)
        worker(*args)

    def poll(self):
        return self.p.exitcode

    def wait(self,timeout):
        self.p.join(timeout)
        return self.p.exitcode


def shared_api():
    prepare_physics()
    import cabinet_release75
    from size_cpu_planner import attach as pool_attach
    sim=cabinet_release75.api()
    cabinet_release75.api=lambda:sim
    native_tasks=len(list(Path('/proc/self/task').iterdir()))
    print('parent threads',native_tasks,flush=True)
    assert native_tasks==1
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert os.environ.get('VK_DRIVER_FILES')=='/dev/null'


def pss():
    return int(next(x.split()[1]for x in Path('/proc/self/smaps_rollup').read_text().splitlines()if x.startswith('Pss:')))/1024


def launch(folder,n,lanes,planners,horizon,modes,offset):
    folder.mkdir(parents=True)
    assert n%lanes==0
    children=[]
    runs=[]
    start=time.monotonic()
    shared=os.environ.get("SHARE_CPU_IMPORTS")=='1'
    if shared:
        assert not planners
        shared_api()
    for i in range(lanes):
        with (folder/f'{i}.log').open('wb') as log:
            if shared:
                children.append(CpuWorker(log,(folder,i,n,lanes,planners,horizon,modes,offset)))
                continue
            children.append(subprocess.Popen([sys.executable,'-Bu',__file__,'worker',str(i),folder,str(n),str(lanes),
                str(planners),str(horizon),','.join(modes),str(offset)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL))
    for r,mode in enumerate(modes):
        wait_for([folder/f'ready-{r}-{i}.json' for i in range(lanes)],time.monotonic()+480,children)
        ready=time.monotonic()
        (folder/f'go-{r}').touch()
        targets=[folder/f'worker-{r}-{i}.json' for i in range(lanes)]
        wait_for(targets,time.monotonic()+900,children)
        reports=[json.loads(p.read_bytes())for p in targets]
        rows=[e for report in reports for e in report['rows']]
        agg=dict(mode=mode,startup=ready-start,execution=max(x['end']for x in reports)-min(x['start']for x in reports),
                 envs=n,lanes=lanes,planners=planners,acts=sum(x['acts']for x in rows),ticks=sum(x['ticks']for x in rows),
                 cpu=sum(x['cpu']for x in reports),pss_mib=sum(x['pss_mib']for x in reports),rss_mib=sum(x['rss_mib']for x in reports),
                 forces=sum(x['forces']for x in rows), digest=hashlib.sha256(''.join(x['digest']for x in sorted(rows,key=lambda x:x['seed'])).encode()).hexdigest(),
                 timers={k:float(np.mean([x['rows'][0]['wall'][k] for x in reports])) for k in rows[0]['wall']})
        print(agg,flush=True)
        runs.append(agg)
        save(folder/'report.json',runs)
        start=time.monotonic()
    for p in children:
        assert p.wait(timeout=65)==0


if __name__=='__main__':
    args=sys.argv[1:]
    child=args[0]=='worker'
    root,count,lanes,cpus,horizon,modes,start=args[2:]if child else args
    params=(int(count),int(lanes),int(cpus),int(horizon),modes.split(','),int(start))
    if child:worker(Path(root),int(args[1]),*params)
    else:launch(Path(root),*params)
