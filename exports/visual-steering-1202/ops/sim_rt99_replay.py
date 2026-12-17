"""Rerun all remaining cache misses with CPU physics; compare all bodies and all cameras."""
from pathlib import Path
import os,sys,json
import numpy as np
from sim_scope79 import Frames,setup,restore

def compare(root):
    host=Frames()
    scope=setup(host)
    from sim_cpu79 import attach
    from cabinet_release75 import action_plan
    from size_eval_episode import points
    from size_runtime import EVALUATION
    target=EVALUATION/'cabinet-placement75-final-25000-cabinet-train-origin192-v1/formal/A'
    key='placement75-route-only-44500 -> placement75-final-25000'
    rows=[]
    for seed,cut in json.loads((root/'rt99/twin.json').read_bytes())['first_miss'][key]:
        case=target/f'seed-{seed}'
        reference=root/'survey79'/str(seed)
        with np.load(reference/'frames.npz')as f:
            poses={int(t):(b,c)for t,b,c in zip(f['steps'],f['bodies'],f['cameras'])}
        commands=action_plan(case).astype(np.float64)
        with np.load(case/'scorer.npz')as f:
            compare=f['step_xyz_tcp_grip_qpos'][:,1:7]
        marks={int(path.stem.split('-')[-1])for path in case.glob('input-*.npz')}
        ep=restore(seed)
        assert host.spec['digest']==json.loads((reference/'events.json').read_bytes())['digest']
        task=ep.task
        task.get_obs=lambda:{}
        counts,_,_,trace=attach(task,'both',False)
        hits=[];misses=[];absent=[]
        for j,command in enumerate(commands):
            if j in marks:
                task._update_render()
                if j not in poses:absent.append(j)
                elif np.array_equal(scope.entity_poses(task.scene),poses[j][0]) and np.array_equal(task.cameras.poses,poses[j][1]):hits.append(j)
                else:misses.append(j)
            task.take_action(command,action_type='qpos')
            assert np.array_equal(points(task).ravel(),compare[j])
        assert bool(task.eval_success)==json.loads((case/'result.json').read_bytes())['native_success']
        assert counts['scores']==counts['ticks']>0
        row=dict(seed=seed,cut=cut,actions=len(commands),ticks=counts['ticks'],won=bool(task.eval_success),
                 hit=hits,changed=misses,absent=absent)
        print(row,flush=True)
        rows.append(row)
        ep.env.offload(clear_cache=True)
    (root/'rt99/replay.json').write_text(json.dumps(rows))

if __name__=='__main__':
    assert os.sched_getaffinity(0)<=set(range(44,52)) and os.getpriority(os.PRIO_PROCESS,0)==19
    compare(Path(sys.argv[1]))
