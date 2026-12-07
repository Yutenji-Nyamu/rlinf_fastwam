"""Start the prepared 5/6 pair and its usual retry monitor after an operator stop."""
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

from terminal_grpo_queue_1204 import B, INDEX, NEW, OWNER, QUEUE, read, save

RULES = OWNER / 'recovery-1128/immediate-v2/dojo'
sys.path.insert(0, str(QUEUE / 'ops'))
from common import same


def attach(directory, argv, cwd, env):
    identity = directory / 'identity.json'
    previous = read(identity) if identity.exists() else {}
    if previous and same(previous):
        command = Path('/proc', str(previous['pid']), 'cmdline').read_bytes().split(b'\0')
        assert os.fsencode(argv[2]) in command and os.fsencode(directory) in command
        return previous
    with (directory / 'outer.log').open('a') as log:
        child = subprocess.Popen(argv, cwd=cwd, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', **env},
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline and child.poll() is None:
        if identity.exists():
            who = read(identity)
            if who['pid'] == child.pid and same(who):
                save(directory / 'registered.json', {'identity': who})
                return who
        time.sleep(.2)
    raise RuntimeError(f'Could not register {directory}, see {directory}/outer.log')


def start():
    assert (B / 'DATA_CREATION_PAUSED.json').is_file()
    handoff = read(NEW / 'handoff.json')
    assert 'data_creation_pause' in handoff
    old = handoff['previous_owner']
    deadline = time.monotonic() + 120
    while same(old) or (same(read(OWNER / 'active-primary-gate.json')['identity'])
                        and read(OWNER / 'identity.json') == old):
        if time.monotonic() >= deadline:
            raise TimeoutError('The previous owner or its retry monitor is still releasing the cards')
        time.sleep(1)
    with (QUEUE / 'priority-handoff.lock').open('a') as first, INDEX.with_suffix('.continuation.lock').open('a') as second:
        fcntl.flock(first, fcntl.LOCK_EX)
        fcntl.flock(second, fcntl.LOCK_EX)
        plan = read(OWNER / 'plan.json')
        assert plan['training_source'] == str(NEW / 'source') and plan['gpus'] == [5, 6]
        assert plan['render_gpus'] == {'5': 5, '6': 6}
        index = read(INDEX)
        assert all(index['slots'][g]['owner'] == str(OWNER) for g in ('5', '6'))
        guard = read(OWNER / 'active-primary-gate.json')
        current = read(OWNER / 'identity.json')
        if current != old and same(current) and same(guard['identity']):
            path = NEW / 'started-while-data-paused.json'
            if not path.exists():
                save(path, {'owner': current, 'watcher': guard['identity'], 'time': time.time()})
            return read(path)
        assert not same(old) and not same(guard['identity'])
        assert read(Path(guard['release']))['phase'] == 'OPERATOR_STOP'
        if current == old:
            backup = NEW / 'previous-head' / 'paused-owner'
            backup.mkdir(exist_ok=True)
            names = ['registered.json', 'released.json', 'status.json', 'driver-identity.json',
                     'formal-driver-identity.json', 'formal-driver.log', 'formal-retry.log',
                     'first-resumed-update.json', 'simulator-retry.json']
            names += [f'native-g{g}{suffix}' for g in (5, 6)
                      for suffix in ('.log', '-identity.json', '-child.json', '-generation.json')]
            for name in names:
                path = OWNER / name
                if path.is_file() and not (backup / name).exists():
                    path.rename(backup / name)
        source = Path(plan['training_source'])
        head = attach(OWNER, [plan['python'], '-uB', source / 'tools/dojo_grpo/pair_owner.py', OWNER],
                      source, {'PYTHONPATH': str(source), 'PAIR_OOM_RETRY_RULES': str(RULES)})
        gate = NEW / 'primary-retry'
        gate.mkdir(exist_ok=True)
        save(gate / 'primary-policy.json', {'mode': 'retry_original'})
        watcher = attach(gate, [plan['python'], '-uB', RULES / 'pair_gate.py', gate, OWNER, 'dojo'],
                         OWNER, {'PYTHONPATH': str(QUEUE / 'ops')})
        save(OWNER / 'active-primary-gate.json', {'identity': watcher, 'release': str(gate / 'released.json'),
                                                   'primary_identity': str(OWNER / 'identity.json')})
        queue = read(QUEUE / 'plan.json')
        for g in ('5', '6'):
            row = index['slots'][g]
            slot = queue['slots'][g]
            slot['external_blockers'] = [watcher if who == guard['identity'] else head if who == row['identity']
                                         else who for who in slot.get('external_blockers', [])]
            row['identity'] = head
        index['updated'] = time.time()
        save(INDEX, index)
        save(QUEUE / 'plan.json', queue)
        receipt = {'owner': head, 'watcher': watcher, 'time': time.time()}
        save(NEW / 'started-while-data-paused.json', receipt)
        return receipt


if __name__ == '__main__':
    print(start())
