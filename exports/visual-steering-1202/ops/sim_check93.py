"""Run the combined router on independent CPU physics up to first new intervention."""
import json,multiprocessing,os,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
from sim_cpu79 import attach,prepare_physics,save
from sim_branch79 import chunks
from sim_screen81 import location,SEEDS

def verify(sim,seed):
    from cabinet_route75 import Drawer75
    root=location('cabinet-placement75-final-25000')/f'seed-{seed}'
    ep=sim['restore'](seed)
    task=ep.task
    route=Drawer75(task,seed,'joint')
    count,_,_,_=attach(task,'both',False)
    previous=ep.env._robot_state(ep.sub)
    j,geometry=0,[]
    labels=set()
    for c in chunks(root):
        assert j==c['start']
        with np.load(root/f'input-{j:04d}.npz') as v:
            actions=v['actions']
            assert np.array_equal(v['state'],np.asarray(previous['qpos_target14'],np.float32))
        veto=root/f'veto-{j:04d}.npy'
        proposal=np.load(veto) if veto.is_file() else actions
        assert route.plan(j,sim['points'](task),previous,proposal)==veto.is_file(), (seed,j,'veto')
        assert route.keys()==c['route'], (seed,j,route.keys(),c['route'])
        labels.update(route.keys())
        for i,action in enumerate(actions):
            task.take_action(action.astype(np.float64),action_type='qpos')
            j+=1
            state=ep.env._robot_state(ep.sub)
            pt=sim['points'](task)
            changed=route.after(j,pt,state,action,actions[i+1:])
            previous=state
            geometry.append([j,*pt.ravel(),*state['left_tcp_pose'][:3],*state['right_tcp_pose'][:3],
                state['left_gripper'],state['right_gripper'],*state['qpos_target14']])
            if changed or task.eval_success or j>=700:break
        if route.prevent:
            assert changed and route.keys()==['prevent','task']
            break
        assert j==c['end'], (seed,j,c['end'])
    with np.load(root/'scorer.npz')as f:
        g=f['step_xyz_tcp_grip_qpos']
        assert np.array_equal(geometry,g[:j]),(seed,j)
        if not route.prevent:
            assert j==len(g) and task.eval_success==json.loads((root/'result.json').read_bytes())['native_success']
    row=dict(seed=seed,actions=j,prevent=bool(route.prevent),used=sorted(labels),
             checks=len(route.checks),hits=sum(r['cached']for r in route.checks))
    ep.env.offload(clear_cache=True)
    return row

def work(k,d,seeds,sim):
    with (d/f'worker-{k}.log').open('wb')as out:
        os.dup2(out.fileno(),1)
        os.dup2(out.fileno(),2)
        for seed in seeds:save(d/f'{seed}.json',verify(sim,seed))

def run(d,lanes):
    d.mkdir()
    prepare_physics()
    from cabinet_release75 import api
    sim=api()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert len(list(Path('/proc/self/task').iterdir()))==1
    ctx=multiprocessing.get_context('fork')
    start=time.monotonic()
    children=[ctx.Process(target=work,args=(k,d,SEEDS[k::lanes],sim))for k in range(lanes)]
    for p in children:p.start()
    for p in children:p.join()
    assert all(p.exitcode==0 for p in children)
    rows=[json.loads((d/f'{seed}.json').read_bytes())for seed in SEEDS]
    result=dict(seeds=len(rows),seconds=time.monotonic()-start,
                completions=sum(not r['prevent'] for r in rows),routes=Counter(k for r in rows for k in r['used']),
                stopped={r['seed']:r['actions']for r in rows if r['prevent']},
                **{k:sum(r[k] for r in rows) for k in ('actions','checks','hits')})
    print(result)
    save(d/'summary.json',result)

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
