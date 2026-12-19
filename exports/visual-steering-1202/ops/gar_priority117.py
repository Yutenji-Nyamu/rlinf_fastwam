"""Insert GAR at the next finished reopen113 checkpoint, then restore the original queue."""
import fcntl
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
import traceback

from size_experiment_queue import B, OPS, PY, STATE, read, save, status

ROOT = STATE / 'cabinet-priority'
OLD = ROOT / 'iteration113'
ATTEMPT = OLD / 'resume9000'
GAR = ROOT / 'gar117'
JOB = Path('/data/chenyiteng/models/cabinet-clean-192/slot2-reopen113-256-adamw')
PREVIOUS = JOB.parent / 'slot3-grasp-256-adamw/checkpoints/global_step_9000'
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='5,6', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           MKL_NUM_THREADS='1', PYTHONPATH=str(B / 'training') + ':' + str(B / 'rlinf'),
           JAX_PLATFORMS='cpu', XLA_PYTHON_CLIENT_PREALLOCATE='false')


def ended(fd, ms=0):
    poll = select.poll()
    poll.register(fd, select.POLLIN)
    return bool(poll.poll(ms))


def identify(pid, cmd, stdout):
    proc = Path('/proc') / str(pid)
    stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
    assert proc.stat().st_uid == os.getuid() and (proc / 'cwd').resolve() == B
    assert (proc / 'fd/1').resolve() == stdout
    assert (proc / 'cmdline').read_bytes().split(b'\0') == [os.fsencode(v) for v in cmd] + [b'']
    return int(stat[1]), int(stat[19])


def active():
    current = read(STATE / 'queue.json')
    assert current['stage'] == 'cabinet_training' and current['phase'] == 'reopen113'
    assert current['slot'] == 2 and current['target'] == 30000 and current['directory'] == str(JOB)
    child = current['pid']
    parent, child_start = identify(child, [PY, '-Bu', OPS / 'cabinet_train113.py', 'run'], OLD / 'joint.log')
    ppid, parent_start = identify(parent, ['python3', '-Bu', OPS / 'cabinet_priority113.py', 'arm', 'resume9000'],
                                  ATTEMPT / 'handoff.log')
    assert ppid == 1 and not (ATTEMPT / 'returned.json').exists() and not (OLD / 'finished.json').exists()
    # The old controller normally returns the cards to slot 3 in its finally block.
    # Transfer ownership before interrupting its child, while its TERM action is still default.
    proc = Path('/proc') / str(parent)
    masks = [int(line.split()[1], 16) for line in (proc / 'status').read_text().splitlines()
             if line.startswith(('SigBlk:', 'SigIgn:', 'SigCgt:'))]
    assert len(masks) == 3 and not any(mask & (1 << (signal.SIGTERM - 1)) for mask in masks)
    assert {STATE / 'owner.lock', OLD / 'handoff.lock'} <= {fd.resolve() for fd in (proc / 'fd').iterdir()}
    launch = max(JOB.glob('launches/*/driver-identity.json')).parent
    info = read(launch / 'driver-identity.json')
    assert info['physical_gpus'] == [5, 6] and info['namespace'] == 'VisualSteeringSftCabinet'
    assert info['uid'] == os.getuid() and info['steps'] == 30000
    command = [PY, '-uB', B / 'training/acceptance_driver.py', '--config-dir', launch, '--config-name',
               'size_ranking', '--runtime', B / 'rlinf', '--receipt-dir', launch, '--namespace', info['namespace']]
    assert identify(info['pid'], command, launch / 'driver.log') == (child, info['start'])
    assert read(PREVIOUS / 'size_complete.json')['step'] == 9000
    assert Path(read(OLD / 'selected-prevent.json')['prevent']).name == 'global_step_22500'
    assert not (GAR / 'returned.json').exists()
    return dict(parent=parent, child=child, driver=info['pid'], launch=str(launch),
                starts=[parent_start, child_start, info['start']])


def check_save(step):
    path = JOB / 'checkpoints' / f'global_step_{step}'
    marker = read(path / 'size_complete.json')
    assert marker['step'] == step and marker['stage'] == JOB.name
    assert all((path / name).stat().st_size for name in ('size_prompt.pt', 'prompt-rank-0.pt', 'prompt-rank-1.pt'))
    return path


def latest():
    return max(int(p.parent.name[12:]) for p in JOB.glob('checkpoints/global_step_*/size_complete.json'))


def lock(file):
    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


def run(script, action, log):
    command = [PY, '-Bu', str(OPS / script), action]
    print(time.ctime(), command, flush=True)
    with log.open('ab') as stream:
        subprocess.run(command, cwd=B, env=ENV, stdin=subprocess.DEVNULL,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def handoff(mode):
    ids = active()
    step = latest()
    check_save(step)
    target = step + 500
    assert target < 30000 and step % 500 == 0
    assert (OPS / 'gar_train117.py').is_file()
    print(time.ctime(), mode, ids, 'next checkpoint', target, flush=True)
    if mode == 'check':
        return
    GAR.mkdir(parents=True, exist_ok=True)
    with (GAR / 'handoff.lock').open('a') as guard:
        lock(guard)
        top, child, driver = handles = [os.pidfd_open(ids[k]) for k in ('parent', 'child', 'driver')]
        assert active() == ids and not any(map(ended, handles))
        save(GAR / 'handoff.json', dict(**ids, target=target, time=time.time(), controller=os.getpid()))
        while latest() < target:
            if ended(driver, 500) or ended(child) or ended(top):
                raise RuntimeError('Existing queue changed before save')
        assert latest() == target
        resume = check_save(target)
        assert active() == ids and not any(map(ended, handles))
        print(time.ctime(), 'complete', resume, flush=True)
        signal.pidfd_send_signal(top, signal.SIGTERM)
        assert ended(top, 15000)
        with (STATE / 'owner.lock').open('a') as owner, (OLD / 'handoff.lock').open('a') as old:
            lock(owner)
            lock(old)
            # Only this driver's normal handler tears down its own Ray namespace.
            signal.pidfd_send_signal(driver, signal.SIGTERM)
            assert ended(driver, 155000) and ended(child, 30000)
            assert read(Path(ids['launch']) / 'outcome.json')['cleanup_completed']
            assert latest() == target and check_save(target) == resume
            try:
                status('gar_training', task='put_object_cabinet', cards=[5, 6],
                       directory=str(GAR), return_to=str(resume))
                run('gar_train117.py', 'run', GAR / 'run.log')
            except Exception as error:
                traceback.print_exc()
                save(GAR / 'training-error.json', dict(error=str(error), time=time.time(), return_to=str(resume)))
            finally:
                print(time.ctime(), 'return to', resume, flush=True)
                save(GAR / 'returned.json', dict(time=time.time(), checkpoint=str(resume)))
                run('cabinet_train113.py', 'reopen', OLD / 'joint.log')
            # Reopen includes all three evaluations. Slot 3 must wait for their selection.
            assert (OLD / 'selected-joint.json').is_file()
            save(OLD / 'finished.json', dict(time=time.time(), return_to=str(PREVIOUS)))
        with (STATE / 'cabinet-controller.log').open('ab') as stream:
            proc = subprocess.Popen([PY, '-uB', str(OPS / 'size_experiment_queue.py')], cwd=B, env=ENV,
                                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        save(ATTEMPT / 'returned.json', dict(pid=proc.pid, time=time.time()))
        print(time.ctime(), 'queue resumed', proc.pid, flush=True)


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in (['check'], ['arm']):
        raise SystemExit('python3 -Bu ops/gar_priority117.py check|arm')
    handoff(sys.argv[1])
