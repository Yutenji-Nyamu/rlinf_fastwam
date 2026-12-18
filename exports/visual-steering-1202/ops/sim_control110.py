"""Isolated RoboTwin gripper speed candidate for both control loops.

A single command reads the active gripper and retains the exact native clamp
for any out-of-range value. Both force calls and all drive writes are preserved.
No policy hooks, GPU rendering, shared cache, or training state.
"""
from pathlib import Path
import numpy as np
import hashlib
import os
import json
import time


def install(robot):
    count = [0, 0]
    sides = {name: (getattr(robot, name + '_gripper'), getattr(robot, name + '_gripper_scale'))
             for name in ('left', 'right')}

    def set_gripper(gripper_val, arm_tag, gripper_eps=0.1):
        robot._entity_qf(robot.left_entity)
        robot._entity_qf(robot.right_entity)
        joints, scale = sides[arm_tag]
        if not 0 <= gripper_val <= 1:
            gripper_val = np.clip(gripper_val, 0, 1)
        if arm_tag == 'left':
            robot.left_gripper_val = gripper_val
        else:
            robot.right_gripper_val = gripper_val
        real = (joints[0][0].get_drive_target()[0] - scale[0]) / (scale[1] - scale[0])
        if not 0 <= real <= 1:
            real = np.clip(real, 0, 1)
        delta = gripper_val - real
        if (delta > gripper_eps > 0) or (delta < gripper_eps < 0):
            gripper_val = real + gripper_eps
        pos = scale[0] + gripper_val * (scale[1] - scale[0])
        for joint, factor, offset in joints:
            target = pos * factor + offset
            error = target - joint.drive_target
            if not -1. <= float(error[0]) <= 1.:
                error = np.clip(error, -1., 1.)
                count[1] += 1
            joint.set_drive_target(target)
            joint.set_drive_velocity_target(error * 0.05)
        count[0] += 1

    robot.set_gripper = set_gripper
    return count


def drawer(n, workers, horizon, order):
    from unittest.mock import patch
    import tempfile
    import sim_cpu79 as sim
    from concurrent.futures import ThreadPoolExecutor
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert os.environ['VK_DRIVER_FILES'] == '/dev/null'
    assert os.environ['SHARE_CPU_IMPORTS'] == '1'
    baseline = sim.attach
    def hook(task, mode, profile):
        if mode == 'direct':
            install(task.robot)
        return baseline(task, 'paired', False)
    # One live physics lane per worker. The exact same tapes run under both modes.
    with tempfile.TemporaryDirectory(prefix='control110-',dir='/dev/shm') as tmp:
        directory = Path(tmp) / 'pair'
        try:
            with patch.object(sim, "attach", hook), patch.object(sim, "ThreadPoolExecutor", lambda n: ThreadPoolExecutor(max_workers=1)):
                sim.launch(directory, n, workers, 0, horizon, order, 0)
        except BaseException:
            for log in directory.glob('*.log'):
                text = log.read_text(errors='replace')
                if 'Traceback' in text:
                    print(text[-850:], flush=True)
                    break
            raise
        rows = json.loads((directory/'report.json').read_text())
        result = []
        for j,row in enumerate(rows):
            workers_data = [json.loads((directory/f'worker-{j}-{i}.json').read_text()) for i in range(workers)]
            entries = [e for part in workers_data for e in part['rows']]
            result.append(dict(mode=order[j],episodes=len(entries),success=sum(e['ok'] for e in entries),
                               actions=row['acts'],ticks=row['ticks'],forces=row['forces'],
                               reset_s=round(row['startup'],4), wall_s=round(row['execution'],4),
                               cpu_s=round(row['cpu'],4),digest=row['digest'],
                               by_seed=[[e['seed'],round(e['elapsed'],4),round(e['on_cpu'],4)] for e in entries]))
        assert len({r['digest'] for r in result}) == 1
        print('MEASURED', json.dumps(result, separators=(',',':')), flush=True)


def sample(root, count, workers, trace=True):
    """Crossover on H50, alternating paired/direct order within each group."""
    import multiprocessing as mp
    from types import SimpleNamespace
    from tempfile import TemporaryDirectory
    import sim_tg79 as tg
    import sim_twin94_cpu as check
    from sim_cpu79 import save
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert os.environ['VK_DRIVER_FILES']=='/dev/null'
    assert count % workers == 0
    scope = tg.setup(None)
    tg.install(scope)
    tg.barrier = SimpleNamespace(wait=lambda timeout: None)
    ctx = mp.get_context('fork')

    def worker(index, tmp):
        with (tmp/f'{index}.log').open('wb') as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            import sim_trial_twin as twin
            base = twin.instrument
            for slot in range(index,count,workers):
                start_mode = slot % 2
                data = []
                for order in (0,1):
                    fast = bool(start_mode ^ order)
                    p = tmp/f'e{slot}-{int(fast)}'
                    hits = None
                    def wrap(task,*args):
                        nonlocal hits
                        if fast:
                            hits = install(task.robot)
                        return base(task,*args)
                    twin.instrument = wrap
                    start = time.process_time()
                    launch = check.replay_ticks if trace else tg.run_one
                    launch(p,root,scope,'archive',(slot // 8)%4,slot%8,False)
                    cpu = time.process_time() - start
                    row = json.loads((p/'step.json').read_bytes())
                    assert not row['diff'] and row['check'] == row['physics_ticks'] == 500
                    assert hits is None or hits[0]>0
                    data.append({'ticks':(p/'ticks.sha256').read_text() if trace else row['state'] + row['scores'],
                                 'fast':fast,'s':row['end']-row['ready'],'cpu':cpu,'counts':hits})
                assert data[0]['ticks']==data[1]['ticks']
                save(tmp/f'case-{slot}.json', data)

    with TemporaryDirectory(prefix='sample110-',dir='/dev/shm') as folder:
        tmp = Path(folder)
        procs = [ctx.Process(target=worker,args=(i,tmp)) for i in range(workers)]
        before = time.monotonic()
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        elapsed = time.monotonic() - before
        for i,p in enumerate(procs):
            if p.exitcode:
                raise RuntimeError((tmp/f'{i}.log').read_text(errors='replace')[-1150:])
        rows = [json.loads((tmp/f'case-{i}.json').read_bytes()) for i in range(count)]
        out = dict(tick_trace=trace, episodes=count,workers=workers,elapsed_s=round(elapsed,4),actions=50*count,
                   checks=count*500,trace=hashlib.sha256(''.join(r[0]['ticks'] for r in rows).encode()).hexdigest())
        for first in ('all','base_first','fast_first'):
            pairs = [pair for pair in rows if first=='all' or pair[0]['fast']==(first=='fast_first')]
            both = []
            for fast in (False,True):
                sub = [r for pair in pairs for r in pair if r['fast']==fast]
                both.append(dict(fast=fast,episodes=len(sub),executor_s=round(sum(r['s'] for r in sub),5),
                                 cpu_s=round(sum(r['cpu'] for r in sub),5),
                                 gripper_calls=sum(r['counts'][0] for r in sub if r['counts']),
                                 saturations=sum(r['counts'][1] for r in sub if r['counts'])))
            out[first] = both
        print('MEASURED',json.dumps(out,separators=(',',':')),flush=True)

def drive_check():
    """Real joint targets at all command endpoints, independent of timing."""
    import sim_cpu79
    sim_cpu79.shared_api()
    from cabinet_release75 import api, action_plan
    sim = api()
    data = sim['EVALUATION'] / 'cabinet-placement75-route-only-44500-cabinet-train-origin192-v1/formal/A'
    seeds = sim['read'](sim['B']/'public/cabinet-train-origin192-v1.json')['seeds']
    worlds = [sim['restore'](0) for _ in range(2)]
    bases = [world.task.robot for world in worlds]
    install(bases[1])
    h = hashlib.sha256()
    def apply(robot, v, side, eps):
        robot.set_gripper(v,side,eps)
        out=[getattr(robot, side+'_gripper_val')]
        for joint, *_ in getattr(robot,side+'_gripper'):
            out.extend([joint.get_drive_target()[0],joint.get_drive_velocity_target()[0]])
        return np.asarray(out,np.float64).tobytes()
    n = 0
    for s in seeds:
        for action in action_plan(data/f'seed-{s}'):
            for cmd,side in [(action[6],'left'),(action[13],'right')]:
                ref,changed = [apply(r,np.float64(cmd),side,.1) for r in bases]
                assert ref==changed,(s,side,n,cmd)
                h.update(ref)
            n+=1
    extra = 0
    for eps in (.1,-.1,0):
        for cmd in (-1.,0.,.01,.1,.5,.9,1.,1.1):
            for side in ('left','right'):
                a,b = [apply(r,np.float64(cmd),side,eps) for r in bases]
                assert a==b,(eps,side,cmd)
                extra+=1
    print('MEASURED',json.dumps(dict(episodes=len(seeds),actions=n,commands=n*2,
          boundary_cases=extra,digest=h.hexdigest())),flush=True)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['te','te-reverse','tg','tg-ticks','drive'])
    args = parser.parse_args()
    if args.mode in ('te','te-reverse'):
        modes = ['paired','direct']
        if args.mode == 'te-reverse':
            modes.reverse()
        drawer(48,8,700,modes)
    elif args.mode in ('tg','tg-ticks'):
        from size_runtime import B
        sample(B/'size-ranking-1207/sim-261214',96,4,args.mode=='tg-ticks')
    else:
        drive_check()
