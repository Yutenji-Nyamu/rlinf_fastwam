"""Dojo control + reward replay. Wrap reads during one control pop only."""
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import json
import os
import time


def use_views(manager):
    # Never carry the read through a physics step. Reuse the existing jaw reader.
    from sim_template80 import bind_jaws
    ctrl = manager.control_manager
    proxy = SimpleNamespace(step=ctrl.pop)
    bind_jaws(proxy,manager)
    ctrl.pop = proxy.step


def replay(route, k, repeat=4, barrier=None):
    from sim_dojo98 import prepare
    import sim_score108 as reward
    import sim_template80 as template
    standard = template.bind_motor
    run = prepare(route,k)
    def apply(manager, variant, meta):
        standard(manager,variant,meta)
        use_views(manager)
    def once(mode, check, stress=False):
        install = standard if mode == 'prior' else apply
        with patch.object(reward.base,'short_step',reward.coarse_test), patch.object(template,'bind_motor',install):
            return run('motor_static',check,stress)
    out = {'route':route, 'k':k}
    for st in (False,True):
        original = run('reference', True, st)
        for method in ('prior','views'):
            trial = once(method,True,st)
            assert trial['digest']==original['digest'],(route,k,method,st)
            assert trial['setters']==original['setters']
        out['sparse' if st else 'regular'] = {a:original[a] for a in ('values','setters','digest')}
    rows={'prior':[],'views':[]}
    timings = []
    for i in range(repeat):
        for method in (('prior','views') if i%2==0 else ('views','prior')):
            if barrier is not None:
                barrier.wait(timeout=180)
            start=time.monotonic()
            run_info=once(method,False)
            timings.append((method,start,time.monotonic()))
            rows[method].append([round(run_info[x],6) for x in ('seconds','reward_step_s')])
    out['samples']=rows
    if barrier is not None:
        out['times']=timings
    return out


def waves():
    """Wall time, measured from first start to last finish within each wave."""
    import multiprocessing as mp
    ctx=mp.get_context('fork')
    cores=sorted(os.sched_getaffinity(0))[:4]
    assert len(cores)==4
    for route, counts in [('DE',(4,3)),('DG',(4,2))]:
        start=0
        for count in counts:
            barrier=ctx.Barrier(count)
            queue=ctx.Queue()
            def worker(index):
                os.sched_setaffinity(0,{cores[index]})
                queue.put(replay(route,start+index,barrier=barrier))
            procs=[ctx.Process(target=worker,args=(i,)) for i in range(count)]
            for task in procs:
                task.start()
            samples=[queue.get(timeout=180) for _ in procs]
            for task in procs:
                task.join()
                assert task.exitcode==0
            totals={'prior':[],'views':[]}
            for row in zip(*(x['times'] for x in samples),strict=True):
                mode=row[0][0]
                assert all(y[0]==mode for y in row)
                totals[mode].append(round(max(y[2] for y in row)-min(y[1] for y in row),6))
            signatures={x['k']:[x['regular']['digest'],x['sparse']['digest']] for x in samples}
            print('WAVE',json.dumps(dict(route=route,start=start,count=count,samples=totals,
                  medians={k:median(v) for k,v in totals.items()},signatures=signatures)),flush=True)
            start+=count


if __name__=='__main__':
    import sys
    assert os.nice(0)==19 and not os.environ.get('CUDA_VISIBLE_DEVICES')
    if sys.argv[1:]==['waves']:
        waves()
        raise SystemExit(0)
    for key in sys.argv[1:]:
        route, index = key[:2],int(key[2:])
        result = replay(route,index)
        print('RESULT', json.dumps(result,separators=(',',':')),flush=True)
