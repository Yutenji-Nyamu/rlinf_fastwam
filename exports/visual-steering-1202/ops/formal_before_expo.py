"""Run the single visual+language SFT after Dojo in the existing waiter."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

BASE = Path('/data/chenyiteng/deployment-20261202/visual-steering56')


def save(path, record):
    temporary = path.with_name(path.name + '.next')
    temporary.write_text(json.dumps(record, indent=2) + '\n')
    temporary.replace(path)


def group_alive(pgid):
    """Only this newly created session, excluding already exited zombies."""
    for path in Path('/proc').glob('[0-9]*'):
        try:
            if path.stat().st_uid != os.getuid():
                continue
            fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) == pgid and int(fields[3]) == pgid and fields[0] != 'Z':
                return True
        except (FileNotFoundError, ProcessLookupError):
            continue
    return False


def launch(config, env, receipt, log_path):
    """Wait for the owned launcher/driver session, never stop shared Ray.

    Ray actors belong to the shared raylet; acceptance_driver owns their
    namespace teardown. Never infer actors from a GPU or signal the raylet.
    """
    child = None
    with log_path.open('a') as log:
        try:
            child = subprocess.Popen(
                ['bash', str(BASE / 'training/launch_sft.sh'), config],
                cwd=BASE / 'rlinf', env={**env, 'SFT_RECEIPT_DIR': str(receipt)},
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
            return child.wait()
        finally:
            if child is not None:
                handlers = {sig: signal.signal(sig, signal.SIG_IGN)
                            for sig in (signal.SIGTERM, signal.SIGINT)}
                try:
                    # subprocess.run kills only bash on owner exceptions.
                    # TERM the owned group so the driver can finish its finally.
                    if group_alive(child.pid):
                        try:
                            os.killpg(child.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    child.wait()
                    while group_alive(child.pid):
                        time.sleep(0.25)
                finally:
                    for sig, handler in handlers.items():
                        signal.signal(sig, handler)


def run_before_expo(owner, status_callback=None):
    owner = Path(owner)
    plan = json.loads((BASE / 'formal-queue.json').read_text())
    if not plan['enabled'] or (BASE / 'formal-complete.json').is_file():
        return
    assert plan['physical_gpus'] == [5, 6]
    assert plan['configs'] == ['sidney_visual']
    assert owner.name == 'fastwam-expo56'

    def status(phase, **fields):
        if status_callback is not None:
            return status_callback(phase, **fields)
        save(owner / 'status.json', dict(phase=phase, time=time.time(),
                                        owner_pid=os.getpid(), **fields))

    if plan.get('collect_before_sft'):
        import runpy
        runpy.run_path(str(BASE / 'ops/before_sft_data.py'))['run_data_before_sft'](status)
    while not ((BASE / 'training/ACCEPTED.json').is_file() and
               Path(plan['dataset_complete']).is_file()):
        status('VISUAL_SFT_WAIT_INPUTS')
        time.sleep(2)
    env = json.loads((BASE / 'sft-environment.json').read_text())
    for config in plan['configs']:
        complete = BASE / (config + '-complete.json')
        if complete.is_file():
            continue
        attempt = 0
        while True:
            attempt += 1
            receipt = BASE / 'training/runs' / f'{config}-formal-{time.time_ns()}'
            status('VISUAL_SFT_BEFORE_EXPO', config=config, attempt=attempt, receipt=str(receipt))
            rc = launch(config, env, receipt, BASE / (config + '-formal.log'))
            outcome_path = receipt / 'outcome.json'
            outcome = json.loads(outcome_path.read_text()) if outcome_path.is_file() else {}
            # A lost driver cannot certify its Ray cleanup. Keep this existing
            # owner alive until the operator repairs that exact job.
            if not outcome.get('cleanup_completed'):
                trigger = BASE / 'formal-retry.json'
                previous = trigger.stat().st_mtime_ns if trigger.is_file() else 0
                status('VISUAL_SFT_NEEDS_CLEANUP', config=config, rc=rc, receipt=str(receipt))
                while (trigger.stat().st_mtime_ns if trigger.is_file() else 0) == previous:
                    time.sleep(2)
                continue
            if rc == 0 and outcome.get('exit_code') == 0:
                save(complete, dict(time=time.time(), config=config, receipt=str(receipt)))
                break
            status('VISUAL_SFT_RETRY', config=config, rc=rc, receipt=str(receipt))
            # acceptance_driver resumes only its latest complete checkpoint.
    if (BASE / 'terminal-grpo-queue.json').is_file() and not (BASE / 'visual-evaluation-complete.json').is_file():
        import runpy
        runpy.run_path(str(BASE / 'ops/after_visual_sft_1204.py'))['main']()
    save(BASE / 'formal-complete.json', dict(time=time.time(), configs=plan['configs']))
