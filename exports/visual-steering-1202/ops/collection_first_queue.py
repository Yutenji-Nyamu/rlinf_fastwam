"""Hand the existing 5/6 owner from finished collection to fresh terminal GRPO."""
import argparse
import fcntl
import hashlib
import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

from terminal_grpo_queue_1204 import B, NEW, OLD, OUT, OWNER, activate, read, save

ORDER = B / 'collection-first-order.json'
RESULT = B / 'results/collection-first-status.json'
DATA = Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')


def collection_receipt(plan, result):
    if not result.get('complete'):
        return None
    def key(row):
        return row['task'], row['seed']
    expected = {key(r) for r in plan['episodes']}
    rows = result['episodes']
    if len(expected) != 3200 or len(rows) != len(expected) or {key(r) for r in rows} != expected:
        raise ValueError('Collection receipt differs from the 50 × 64 plan')
    if not all(r['status'] in ('natural_success','recovered','natural_failure','infrastructure_skipped') and not r.get('recovery_deferred') for r in rows):
        raise ValueError('Collection still has unfinished recovery attempts')
    return dict(episodes=len(rows), time=result['time'], root=plan['output'])


def own_running(entry, plan_path=None):
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if p.stat().st_uid != os.getuid():
                continue
            argv = (p / 'cmdline').read_bytes().split(b'\0')
            if os.fsencode(entry) in argv and (plan_path is None or os.fsencode(plan_path) in argv):
                return True
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    return False


def sft_ready(joint, release, checkpoints, handoff):
    if not handoff.is_file() or not joint.is_file() or not release.is_file():
        return False
    proof = read(release)
    if (not proof.get('published') or proof.get('dataset') != 'robotwin50-visual-language-joint'
            or not proof.get('url', '').startswith('https://github.com/Yutenji-Nyamu/rlinf_fastwam/releases/tag/')
            or proof.get('build_sha256') != hashlib.sha256(joint.read_bytes()).hexdigest()):
        return False
    return any(read(p).get('step') == 300 and read(p).get('time',0) >= read(handoff)['time'] for p in checkpoints)


def find_joint_release(joint, receipt):
    """Recognize the release of this exact build directly from GitHub."""
    if not joint.is_file():
        return
    sha = hashlib.sha256(joint.read_bytes()).hexdigest()
    if receipt.is_file() and read(receipt).get('build_sha256') == sha:
        return
    command=['gh','api','repos/Yutenji-Nyamu/rlinf_fastwam/releases?per_page=100']
    result=subprocess.run(command,capture_output=True,timeout=45)
    if result.returncode:
        return
    for release in json.loads(result.stdout):
        if release['draft'] or not release['published_at']:
            continue
        if any(a['state']=='uploaded' and a.get('digest')=='sha256:'+sha for a in release['assets']):
            save(receipt,dict(published=release['published_at'],dataset='robotwin50-visual-language-joint',
                              url=release['html_url'],build_sha256=sha))
            return


def status(phase, **extra):
    record = dict(time=time.time(), phase=phase, **extra)
    save(RESULT, record)
    print(json.dumps(record), flush=True)


def watch():
    with (B/'collection-first-watcher.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        handoff = NEW / 'handoff.json'
        plan_file = B / 'collection-queue.json'
        plan = read(plan_file)
        complete = Path(plan['output']) / 'COLLECTION_COMPLETE.json'
        if not handoff.exists():
            status('waiting_for_collection_and_recovery', pid=os.getpid(), expected=len(plan['episodes']))
            while not handoff.exists() and (not complete.is_file() or (B/'DATA_CREATION_PAUSED.json').is_file()):
                time.sleep(15)
            if not handoff.exists():
                finished = collection_receipt(plan,read(complete))
                if finished is None:
                    raise ValueError('Collection completion marker is inconsistent')
                while own_running(B/'inference/parallel_natural_collection.py',plan_file):
                    time.sleep(3)
                status('handing_finished_collection_to_terminal_grpo',collection=finished)
                activate(finished)
        receipt=read(handoff)
        if not {'collection','data_creation_pause'}.intersection(receipt) or read(OWNER/'plan.json')['training_source']!=str(NEW/'source'):
            raise ValueError('Terminal GRPO owner or predecessor mismatch')
        while own_running(B/'ops/visual_priority_pipeline_1204.py'):
            time.sleep(3)
        # The GPU owner starts GRPO from its new plan. This process only prepares data on CPU.
        while not (DATA/'joint/BUILD_COMPLETE.json').is_file():
            try:
                runpy.run_path(str(B/'ops/before_sft_data.py'))['run_data_before_sft'](status)
            except subprocess.CalledProcessError as exc:
                status('retrying_cpu_data_preparation', returncode=exc.returncode)
                time.sleep(60)
        status('joint_ready_for_interactive_review_and_release')


def arm():
    plan_file = B / 'collection-queue.json'
    plan = read(plan_file)
    assert plan['physical_gpus']==[5,6] and len(plan['episodes'])==3200
    terminal=read(B/'terminal-grpo-queue.json')
    assert terminal['resume'] is None and terminal['episodes_per_round']==256 and terminal['group_size']==8
    assert read(NEW/'cpu-terminal-check.json')['passed']
    if not (NEW/'handoff.json').exists():
        assert read(OWNER/'plan.json')['training_source']==str(OLD/'source')
    assert 'ops/formal_before_expo.py' in (Path.home()/'deployment-20261128/fastwam-expo47/q_owner.py').read_text()
    formal=read(B/'formal-queue.json')
    assert formal['enabled'] and formal['configs']==['sidney_visual']
    sequence=['natural_collection_and_recovery','fresh_terminal_grpo','joint_release_then_one_visual_sft','paired_50_task_evaluation']
    formal.update(after='fresh_terminal_grpo_and_joint_release',collect_before_sft=True)
    terminal.update(after='collection',state='queued_after_natural_collection_and_recovery')
    terminal.pop('visual_completion',None)
    terminal['predecessor_receipt']=str(Path(plan['output'])/'COLLECTION_COMPLETE.json')
    save(B/'terminal-grpo-queue.json',terminal)
    save(B/'formal-queue.json',formal)
    save(ORDER,dict(gpus=[5,6],sequence=sequence,parallel_cpu='label, review and package successful collection',joint_release_receipt=str(DATA/'joint/training-release.json')))
    # Avoid rewriting the running collector's plan; its inputs and seeds are unchanged.
    with (B/'collection-first-watcher.log').open('a') as log:
        child=subprocess.Popen([sys.executable,'-uB',__file__,'watch'],env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps(dict(armed=True,watcher_start=child.pid,sequence=sequence)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['arm','watch','wait-sft'])
    mode=parser.parse_args().mode
    if mode=='arm':
        arm()
    elif mode=='watch':
        watch()
    else:
        joint=DATA/'joint/BUILD_COMPLETE.json'; receipt=Path(read(ORDER)['joint_release_receipt'])
        while not sft_ready(joint,receipt,
                            OUT.glob('*/checkpoints/global_step_300/dojo-complete.json'),NEW/'handoff.json'):
            try:
                find_joint_release(joint,receipt)
            except (subprocess.TimeoutExpired,OSError):
                pass
            time.sleep(30)
