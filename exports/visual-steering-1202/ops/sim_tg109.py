"""Drawer TG: use the step's own final RGB for the H50 replay audit.

archive/cpu use saved RGB only. native is an explicitly scheduled benchmark,
not a live policy, a training switch, or a cross-evaluation image cache.
"""
import argparse
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
from statistics import mean
import sys
import tempfile
from time import time_ns
from unittest.mock import patch


def read(path):
    return json.loads(path.read_bytes())


def step_with_rgb(ep, actions):
    """Observe the existing get_obs call. Never request a second image."""
    captures = []
    native = ep.task.get_obs

    def tap(*args, **kwargs):
        packet = native(*args, **kwargs)
        views = packet['observation']
        captures.append(tuple(views[k]['rgb'] for k in ('head_camera', 'left_camera', 'right_camera')))
        return packet

    with patch.object(ep.task, 'get_obs', tap):
        result = ep.sub.step(actions)
    if len(captures) != 1:
        raise ValueError('expected exactly one native camera capture inside the last H50 step')
    return result, captures[0]


def adapt_stage(src):
    """Modify only this run's temporary sim_trial_twin.py, retaining its signature."""
    call = '            out = ep.sub.step(actions)'
    photo = '            frame()\n        if not counts["physics_ticks"]'
    assert src.count(call) == src.count(photo) == 1
    out = src.replace(call, '            from sim_tg109 import step_with_rgb\n            out, raw = step_with_rgb(ep, actions)')
    out = out.replace(photo, '            for image in raw: emit(pixels, image)\n        if not counts["physics_ticks"]')
    compile(out, '<TG only>', 'exec')
    return out


def verify(ref, case):
    """Same old four references, just three new raw frames. No synthetic files."""
    import numpy as np
    from sim_trial_queue import compare
    diff = compare('TG', ref, case)
    assert not any(diff.values()), (case, diff)
    for m in range(8):
        assert not (case / f'view{m}-3.npy').exists()
        for k in range(4):
            x = np.load(ref / f'view{m}-{k}.npy', allow_pickle=False)
            y = np.load(case / f'view{m}-{min(k, 2)}.npy', allow_pickle=False)
            assert x.dtype == y.dtype and np.array_equal(x, y), (case, m, k)
    return 8


def run_native():
    # Reuse the scoped 96-way launcher. The user must have assigned GPU 6.
    from sim_twin94_native import HOME, save
    import sim_twin94_native as runner
    import shutil
    os.environ['SIM_TWIN_TASK'] = 'put_object_cabinet'
    output = HOME / 'accel79' / f'tg109-{time_ns()}'
    stage = runner.stage

    def staged(path):
        service = stage(path)
        target = path / 'src' / 'sim_trial_twin.py'
        target.write_text(adapt_stage(target.read_text()))
        shutil.copyfile(Path(__file__), target.with_name('sim_tg109.py'))
        return service

    with patch.object(runner, 'stage', staged), patch.object(runner, 'verify', verify):
        result = runner.run(output, 'resident')
    result.update(raw_views_recorded=result['verified'] * 3, reshoots=0)
    save(output / 'result.json', result)
    print(output, json.dumps(result))


def archive(root):
    source = (root/'src/sim_trial_twin.py').read_text()
    adapt_stage(source)
    waves = []
    for wave in range(2):
        episodes, tail, overlaps, cameras, real_clock = [], [], [], [], []
        for worker in range(12):
            case = root/'resident'/str(worker)/str((worker + wave) % 4)/'case'
            group = read(case/'lane-0.json')['episodes']
            assert sorted(x['member'] for x in group) == list(range(8))
            assert len({r['actions'] for r in group}) == len({r['state'] for r in group}) == 8
            prof = [json.loads(r) for r in (case/'build.jsonl').read_text().splitlines()]
            cameras.append(sum(r['elapsed']['load_camera'] for r in prof))
            real_clock.append(read(case/'clock.json')['wall'])
            real, extra = [], []
            for r in group:
                files = [case/f"view{r['member']}-{i}.npy" for i in range(4)]
                h = [sha256(p.read_bytes()).digest() for p in files]
                assert h[0] == h[1] and h[2] == h[3] and h[0] != h[2]
                real.append(files[2].stat().st_mtime)
                extra.append(files[3].stat().st_mtime)
                assert real[-1] <= extra[-1]
                assert r['steps'] == 50 and r['physics_ticks'] == r['checks'] == 500
            episodes.extend(group)
            tail.append(max(extra)-max(real))
            overlaps.append(sum(t < max(real) for t in extra))
        waves.append(dict(episodes=len(episodes),
                          groups_with_eight_different_trajectories=len(cameras),
                          mean_group_load_camera_s=round(mean(cameras),6),
                          mean_group_wall_s=round(mean(real_clock),6),
                          identical_final_pairs=len(episodes),
                          step_s=round(mean(x['timers']['env_step'] for x in episodes),6),
                          with_audit_s=round(mean(x['seconds'] for x in episodes),6),
                          mean_group_tail_s=round(mean(tail),6),
                          concurrent_reshoots=sum(overlaps)))
    return dict(waves=waves, stage_input_sha256=sha256(source.encode()).hexdigest())


def run_cpu(home, count):
    """Replay each distinct H50 trace through the native CPU simulator.
    Use no saved view3 as input, the older two endpoint references are enough.
    """
    import numpy as np
    from types import SimpleNamespace
    import sim_tg79 as tg
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert os.environ.get('VK_DRIVER_FILES')=='/dev/null'
    scope = tg.setup(None)
    tg.install(scope)

    class TwoViews(tg.Tape):
        def __init__(self, source, case, member):
            tg.Archive.__init__(self, case)
            self.batches = [np.load(source/f'view{member}-{j}.npy',allow_pickle=False) for j in (0,2)]
            self.n = 0

    # Same real reset, state/score hooks, step, hashes and end checks as the
    # existing central-render CPU test. Swap only the redundant post-step draw.
    src = inspect.getsource(tg.run_one)
    step, final = '    obs=ep.sub.step(action)', '    frame()\n    end='
    assert src.count(step) == src.count(final) == 1
    src = src.replace(step,'    obs,raw=step_with_rgb(ep,action)')
    src = src.replace(final,'    for image in raw:signature(pixels,image)\n    end=')
    env = dict(vars(tg), step_with_rgb=step_with_rgb, Tape=TwoViews,
               barrier=SimpleNamespace(wait=lambda timeout: None))
    exec(compile(src, '<TG CPU>', 'exec'),env)
    indices = list(range(count))
    results=[]
    with tempfile.TemporaryDirectory(prefix='tg109-',dir='/dev/shm') as work:
        root=Path(work)
        def worker(index):
            with (root/f'{index}.log').open('w') as log:
                os.dup2(log.fileno(),1)
                os.dup2(log.fileno(),2)
                env['run_one'](root/str(index),home,scope,'archive',index//8,index%8,False)
        import multiprocessing as mp
        ctx = mp.get_context('fork')
        for ix in range(0,len(indices),2):
            batch = indices[ix:ix+2]
            jobs = [ctx.Process(target=worker,args=(i,)) for i in batch]
            for proc in jobs:
                proc.start()
            for i,proc in zip(batch,jobs):
                proc.join()
                if proc.exitcode:
                    raise RuntimeError((root/f'{i}.log').read_text(errors='replace')[-1250:])
                row=read(root/str(i)/'step.json')
                assert not row['diff'] and row['check']==row['physics_ticks']==500, row
                results.append(row)
    wanted = ('seed','member','steps','physics_ticks','state','scores','rgb','first_success_tick','success')
    key = [[r[k] for k in wanted] for r in results]
    return dict(episodes=len(key),actions=sum(r['steps'] for r in results),
                checks=sum(r['check'] for r in results),mismatch=0,
                trace=sha256(json.dumps(key,separators=(',',':')).encode()).hexdigest())


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['archive','cpu','native'])
    parser.add_argument('directory',nargs='?',type=Path)
    parser.add_argument('--count',default=32,type=int,choices=[1,8,32])
    opt=parser.parse_args()
    if opt.mode=='native':
        run_native()
    elif opt.mode=='archive':
        print(json.dumps(archive(opt.directory)))
    else:
        print(json.dumps(run_cpu(opt.directory,opt.count)))
