"""CPU, no Vulkan. Replay the candidate command tape and look up prior native images.
The target state log and image bytes are opened to verify results only AFTER deciding hits.
"""
import json,os,time,sys
from pathlib import Path
import numpy as np
from sim_scope79 import Frames,setup,restore

def read(path):
    return json.loads(path.read_bytes())

def pair(root,host,scope,seed):
    from sim_cpu79 import attach
    from cabinet_release75 import action_plan
    from size_runtime import EVALUATION
    from size_eval_episode import points
    old,new=[EVALUATION/f'cabinet-placement75-{tag}-cabinet-train-origin192-v1/formal/A/seed-{seed}'
             for tag in ('route-only-44500','final-25000')]
    bundle=root/'survey79'/str(seed)
    with np.load(bundle/'frames.npz')as f:
        frames={int(t):(b,c)for t,b,c in zip(f['steps'],f['bodies'],f['cameras'])}
    with np.load(old/'scorer.npz')as f:
        prior=f['step_xyz_tcp_grip_qpos']
    actions=action_plan(new)
    reference=action_plan(old)
    # These timestamps indicate requests for images, not what the policy saw.
    marks={int(k.stem.split('-')[-1])for k in new.glob('input-*.npz')}
    start=time.perf_counter()
    ep=restore(seed)
    assert host.spec['digest']==read(bundle/'events.json')['digest']
    task=ep.task
    task.get_obs=lambda:{}
    counts,_,_,_=attach(task,'both',False)
    state=ep.env._robot_state(ep.sub)
    ready=time.perf_counter()
    aligned=True
    hits=[];misses=[];geometry=[]
    cut=None;lookup=0.
    for j,command in enumerate(actions):
        if j in marks:
            before=time.perf_counter()
            task._update_render()
            aligned=aligned and j in frames and np.array_equal(scope.entity_poses(task.scene),frames[j][0]) and np.array_equal(task.cameras.poses,frames[j][1])
            if aligned:
                with np.load(old/f'input-{j:04d}.npz')as stored:
                    aligned=np.array_equal(np.asarray(state['qpos_target14'],dtype='f'),stored['state'])
                    if aligned:
                        # Return pixels using only the old recording.
                        hits.append((j,stored['head'],stored['wrists']))
            if not aligned:misses.append(j)
            lookup+=time.perf_counter()-before
        task.take_action(command.astype(np.float64),action_type='qpos')
        state=ep.env._robot_state(ep.sub)
        geometry.append([j+1,*points(task).ravel(),*state['left_tcp_pose'][:3],*state['right_tcp_pose'][:3],
                         state['left_gripper'],state['right_gripper'],*state['qpos_target14']])
        aligned=aligned and j<len(reference) and np.array_equal(command,reference[j]) and np.array_equal(geometry[-1],prior[j])
        if not aligned and cut is None:cut=j+1
        if task.eval_success:break
    elapsed=time.perf_counter()-ready
    # Audit with the candidate's own records only now.
    assert len(geometry)==len(actions) and len(marks)==len(hits)+len(misses)
    with np.load(new/'scorer.npz')as f:
        assert np.array_equal(geometry,f['step_xyz_tcp_grip_qpos'])
    for j,h,w in hits:
        with np.load(new/f'input-{j:04d}.npz')as f:
            assert np.array_equal(h,f['head']) and np.array_equal(w,f['wrists'])
    assert counts['scores']==counts['ticks']>0 and bool(task.eval_success)==read(new/'result.json')['native_success']
    ep.env.offload(clear_cache=True)
    return dict(seed=seed,hits=[j for j,_,_ in hits],misses=misses,first_diff=cut,setup=ready-start,play=elapsed,lookup=lookup,
                actions=len(geometry),ticks=counts['ticks'],won=bool(task.eval_success),old_won=read(old/'result.json')['native_success'])

def run(root):
    assert os.sched_getaffinity(0)=={40,41} and os.getpriority(os.PRIO_PROCESS,0)==19
    import multiprocessing as mp
    host=Frames()
    scope=setup(host)
    assert len(list(Path('/proc/self/task').iterdir()))==1
    def test(seeds):
        for seed in seeds:
            row=pair(root,host,scope,seed)
            (root/f'rt99/live-{seed}.json').write_text(json.dumps(row))
    start=time.perf_counter()
    groups=[[563,1176,1008],[1519,1842,1954]]
    ps=[mp.get_context('fork').Process(target=test,args=(group,)) for group in groups]
    for p in ps:p.start()
    for p in ps:p.join()
    assert all(p.exitcode==0 for p in ps)
    result=dict(wall=time.perf_counter()-start,cases=[read(root/f'rt99/live-{seed}.json')for g in groups for seed in g])
    (root/'rt99/physics.json').write_text(json.dumps(result))

if __name__=='__main__':run(Path(sys.argv[1]))
