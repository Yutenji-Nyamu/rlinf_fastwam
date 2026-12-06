"""CPU scheduling checks; no simulator, policy or GPU initialization."""
from collections import Counter
import threading
import time

from parallel_natural_collection import completed_trials, saved_natural_wave
from natural_failure_pipeline import write


def items(count):
    return [dict(task=f'task-{i//2}',seed=i) for i in range(count)]


def test_recovery_only_resume_requires_every_initial_outcome(tmp_path):
    queue=items(2)
    def save(item,status):
        write(tmp_path/item['task']/f"seed-{item['seed']}"/'done.json',dict(**item,status=status))
    save(queue[0],'natural_failure')
    assert saved_natural_wave(tmp_path,queue) is None
    save(queue[1],'collection_error')
    assert saved_natural_wave(tmp_path,queue) is None
    save(queue[1],'recovered')
    assert len(saved_natural_wave(tmp_path,queue))==2


def test_other_task_refills_while_one_trial_is_still_running():
    release=threading.Event();next_task_started=threading.Event();rows=[]
    calls=[]
    def trial(item,gpu,recover):
        calls.append((item['seed'],gpu,recover))
        if item['seed']==0:
            assert release.wait(5), 'test slow trial was not released'
        if item['task']=='task-1':next_task_started.set()
        return {**item,'status':'natural_success'}
    runner=threading.Thread(target=lambda: rows.extend(completed_trials(items(4),1,trial)))
    runner.start()
    try:
        assert next_task_started.wait(3), 'task-1 waited behind task-0 slow tail'
        assert not release.is_set()
    finally:
        release.set();runner.join(5)
    assert not runner.is_alive()
    assert sorted(r['seed'] for r in rows)==list(range(4))
    assert next(gpu for seed,gpu,_ in calls if seed==2)==6


def test_each_gpu_limit_and_natural_recovery_do_not_overlap():
    active=Counter();peak=Counter();finished=Counter();lock=threading.Lock()
    def trial(item,gpu,recover):
        phase='recovery' if recover else 'natural'
        with lock:
            if recover:assert finished['natural']==12
            active[(phase,gpu)]+=1;peak[(phase,gpu)]=max(peak[(phase,gpu)],active[(phase,gpu)])
        time.sleep(.005)
        with lock:
            active[(phase,gpu)]-=1;finished[phase]+=1
        return {**item,'status':'recovered' if recover else 'natural_failure'}
    natural=list(completed_trials(items(12),2,trial))
    recovery=list(completed_trials(items(12),1,trial,recover=True))
    assert len(natural)==len(recovery)==12
    assert not any(active.values())
    assert all(peak[('natural',gpu)]<=2 and peak[('recovery',gpu)]<=1 for gpu in (5,6))


def test_failed_trial_does_not_stop_refilling():
    def trial(item,gpu,recover):
        if item['seed']==1:raise RuntimeError('one simulator failed')
        return {**item,'status':'natural_success'}
    rows=list(completed_trials(items(8),1,trial))
    assert sorted(r['seed'] for r in rows)==list(range(8))
    error=next(r for r in rows if r['seed']==1)
    assert error['status']=='collection_error'
    assert error['error']=='one simulator failed'


def test_deferred_infrastructure_refills_without_waiting_for_a_slow_repair():
    release=threading.Event()
    retried=threading.Event()
    calls=Counter()
    rows=[]
    def trial(item,gpu,recover):
        seed=item['seed']
        calls[seed]+=1
        if seed==0:assert release.wait(5)
        if seed==1:
            if calls[seed]==2:retried.set()
            return {**item,'status':'natural_failure','recovery_deferred':True,
                    'recovery_outcome':'selection_route_unavailable','recovery_attempt_budget':0}
        return {**item,'status':'natural_failure','recovery_deferred':False}
    thread=threading.Thread(target=lambda:rows.extend(completed_trials(items(3),1,trial,recover=True)))
    thread.start()
    try:
        assert retried.wait(3)
    finally:
        release.set();thread.join(5)
    assert calls=={0:1,1:2,2:1}
    assert sorted(r['seed'] for r in rows)==[0,1,2]
    assert next(r for r in rows if r['seed']==1)['recovery_attempt_budget']==0


def test_native_reset_seed_change_is_returned_for_progress():
    queue=items(1)
    def trial(item,gpu,recover):
        item['seed']+=64
        return {**item,'status':'natural_success'}
    rows=list(completed_trials(queue,1,trial))
    assert rows[0]['seed']==queue[0]['seed']==64
