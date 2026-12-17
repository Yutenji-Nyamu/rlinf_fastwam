"""Record the three missing suffixes at policy-call boundaries without creating a display."""
from pathlib import Path
import json,multiprocessing,os,sys
import numpy as np
from sim_scope79 import Frames,setup,restore

def capture(root,host,scope,rows):
    from sim_cpu79 import attach
    from cabinet_release75 import action_plan
    from size_runtime import EVALUATION
    from size_eval_episode import points
    target=EVALUATION/'cabinet-placement75-final-25000-cabinet-train-origin192-v1/formal/A'
    for row in rows:
        seed=row['seed']
        old=root/'survey79'/str(seed)
        case=target/f'seed-{seed}'
        dest=root/'rt102/poses'/str(seed)
        marks={int(p.stem.split('-')[-1])for p in case.glob('input-*.npz')}
        assert sorted(marks)==row['hits']+row['misses']
        tape=action_plan(case).astype(np.float64)
        with np.load(case/'scorer.npz') as f:
            logged=f['step_xyz_tcp_grip_qpos']
        ep=restore(seed)
        assert host.spec['digest']==json.loads((old/'events.json').read_bytes())['digest']
        task=ep.task
        task.get_obs=lambda:{}
        counts,_,_,_=attach(task,'both',False)
        bodies,cameras,steps=[],[],[]
        for j,action in enumerate(tape):
            if j in marks:
                task._update_render()
                bodies.append(scope.entity_poses(task.scene).copy())
                cameras.append(task.cameras.poses.copy())
                steps.append(j)
            task.take_action(action,action_type='qpos')
            state=ep.env._robot_state(ep.sub)
            live=[j+1,*points(task).ravel(),*state['left_tcp_pose'][:3],*state['right_tcp_pose'][:3],
                  state['left_gripper'],state['right_gripper'],*state['qpos_target14']]
            assert np.array_equal(live,logged[j])
        assert counts['scores']==counts['ticks']==row['ticks']
        assert bool(task.eval_success)==row['won'] and len(tape)==len(logged)==row['actions']
        ep.env.offload(clear_cache=True)
        with np.load(old/'frames.npz')as f:
            base={int(t):(b,c) for t,b,c in zip(f['steps'],f['bodies'],f['cameras'])}
        hits=[j for j,b,c in zip(steps,bodies,cameras) if j in base and
              np.array_equal(b,base[j][0]) and np.array_equal(c,base[j][1])]
        assert hits==row['hits']
        dest.mkdir(parents=True,exist_ok=True)
        np.savez(dest/'frames.npz',steps=steps,bodies=bodies,cameras=cameras)
        with np.load(dest/'frames.npz')as f:
            assert np.array_equal(f['bodies'],bodies) and np.array_equal(f['cameras'],cameras)
            assert np.array_equal(f['steps'],steps)
        print('saved',seed,len(steps),len(hits),row['misses'],flush=True)

def run(root):
    assert os.sched_getaffinity(0)=={40,41} and os.getpriority(os.PRIO_PROCESS,0)==19
    records=json.loads((root/'rt99/physics.json').read_bytes())['cases']
    data={r['seed']:r for r in records if r['misses']}
    assert set(data)=={1176,1519,1842}
    host=Frames()
    scope=setup(host)
    assert len(list(Path('/proc/self/task').iterdir()))==1
    ctx=multiprocessing.get_context('fork')
    jobs=[ctx.Process(target=capture,args=(root,host,scope,[data[k]for k in group]))for group in ((1176,1842),(1519,))]
    for p in jobs:p.start()
    for p in jobs:p.join()
    assert all(p.exitcode==0 for p in jobs)
    print('completed',flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
