"""Run four pending production recoveries beside the existing ten slots per GPU."""
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'inference'))
from parallel_natural_collection import gpu_rows, saved_natural_wave
from natural_failure_pipeline import read, write


def processes():
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = [os.fsdecode(s) for s in (proc/'cmdline').read_bytes().split(b'\0') if s]
            yield int(proc.name), int((proc/'stat').read_text().rsplit(')', 1)[1].split()[1]), args
        except (OSError, ValueError):
            continue


def report():
    root=Path(read(BASE/'collection-queue.json')['output'])
    trial=read(root/'parallel-runtime/recovery-width12-trial.json')
    start=trial['start']
    end=min(trial.get('end',time.time()),start+900)
    seconds=end-start
    windows={k:{'teacher':0,'prefix_replay':0} for k in ('before','after')}
    for done in root.glob('*/seed-*/recovery-0[1-3]/native_steps/*/steps.jsonl'):
        phase=done.parent.name
        if phase not in windows['before'] or done.stat().st_mtime<start-seconds:continue
        with os.scandir(done.parent) as stream:
            for row in stream:
                if row.name.startswith('step-') and row.name.endswith('.npz'):
                    mtime=row.stat().st_mtime
                    if start-seconds<=mtime<end:
                        windows['before' if mtime<start else 'after'][phase]+=1
    current=[]
    for case in trial['cases']:
        folder=root/case['task']/f"seed-{case['seed']}"
        attempts=sorted(p for p in folder.glob('recovery-0[1-3]') if p.is_dir())
        current.append({**case,'attempts':len(attempts),'candidates':sum((p/'teacher_program.executed.json').is_file() for p in attempts),
            'simulation_answers':sum((p/'receipt.json').is_file() for p in attempts),'status':read(folder/'done.json')['status']})
    return dict(snapshot=time.strftime('%Y-%m-%d %H:%M:%S %z'),start=start,seconds_per_window=round(seconds,1),
        recorded_native_actions=windows,rate_actions_per_second={k:round(sum(v.values())/seconds,2) for k,v in windows.items()},
        workers_per_gpu=dict(baseline=10,trial=12),released_policy_processes=len(trial['released_policy_pids']),
        stage=current,finished=len(trial['finished']),gpu_at_snapshot=gpu_rows())


def run():
    plan = read(BASE/'collection-queue.json')
    root = Path(plan['output'])
    runtime = root/'parallel-runtime'
    receipt = runtime/'recovery-width12-trial.json'
    if receipt.is_file():
        return
    snapshot = saved_natural_wave(root, plan['episodes'])
    scheduler = read(runtime/'scheduler.json')
    if (snapshot is None or len(snapshot) != 3200 or plan['physical_gpus'] != [5,6]
            or scheduler['recovery_envs_per_gpu'] != 10 or read(root/'progress.json').get('phase') != 'recovery'):
        raise RuntimeError('The live queue must be in its standalone recovery phase')
    env = {**os.environ, **read(BASE/'inference-environment.json'),
           'RPENT_VISUAL_STAGE_TOOLS':'1','RPENT_SHARED_POLICY':'1','RPENT_CAPTURE_TIMING':'1',
           'RPENT_CAPTURE_CAMERAS':plan.get('capture_cameras','policy3'),
           'RPENT_RAY_SPP':str(plan.get('ray_spp',32)), 'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
           'PYTHONPATH':str(BASE/'rpent')}
    # The two services were started by this scheduler for the completed natural wave.
    # Each recovery replays recorded qpos and uses an env-only runtime.
    rows = list(processes())
    owner = scheduler['pid']
    if not any(pid==owner and str(BASE/'inference/parallel_natural_collection.py') in args for pid,_,args in rows):
        raise RuntimeError('Scheduler process changed')
    active = {Path(args[args.index('--plan')+1]).parent for _,_,args in rows
              if str(BASE/'inference/natural_failure_pipeline.py') in args and '--plan' in args}
    services = {pid:args for pid,ppid,args in rows if ppid==owner and str(BASE/'inference/batched_pi05.py') in args
                and '--metrics' in args and Path(args[args.index('--metrics')+1]).parent==runtime}
    if len(services) not in (0, 2):
        raise RuntimeError('Unexpected number of resident policy processes')
    for pid in services:
        os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic()+30
    while set(services).intersection(pid for pid,_,args in processes() if args):
        if time.monotonic()>deadline:
            raise RuntimeError('Resident policy process did not release its GPU')
        time.sleep(.5)
    # Tail cases stay far from the active wave. Per-seed locks also prevent a second
    # execution if the global scheduler catches up or resumes during the probe.
    cases = []
    for item in reversed(plan['episodes']):
        key = item['task'], item['seed']
        folder = root/key[0]/f'seed-{key[1]}'
        row = snapshot[key]
        if (row['status']=='natural_failure' and row.get('recovery_deferred') and folder not in active
                and not (folder/'recovery-01').exists() and all(i['task']!=key[0] for i in cases)):
            cases.append(item)
            if len(cases)==4:break
    if len(cases)!=4:
        raise RuntimeError('Expected four unstarted production cases')
    start=time.time()
    state=dict(start=start,pid=os.getpid(),owner=owner,released_policy_pids=sorted(services),baseline_envs_per_gpu=10,
               extra_envs_per_gpu=2,capacity_per_gpu=12,cases=[dict(task=i['task'],seed=i['seed'],gpu=5+j%2) for j,i in enumerate(cases)],
               gpu_after_release=gpu_rows(),finished=[])
    write(receipt,state)
    def execute(item,gpu):
        folder=root/item['task']/f"seed-{item['seed']}"
        local=folder/'capacity-recovery-plan.json'
        write(local,{**plan,'partial':True,'episodes':[item],'execution_gpu':gpu,'policy_endpoint':None,
                     'defer_recovery':False,'progress_path':str(folder/'capacity-recovery-progress.json')})
        with (folder/'capacity-recovery-pipeline.log').open('a') as log:
            proc=subprocess.run([sys.executable,'-uB',str(BASE/'inference/natural_failure_pipeline.py'),'--plan',str(local)],
                 cwd=BASE/'rpent',env={**env,'CUDA_VISIBLE_DEVICES':str(gpu)},stdout=log,stderr=subprocess.STDOUT)
        row=read(folder/'done.json')
        return dict(task=item['task'],seed=item['seed'],gpu=gpu,status=row['status'],
                    recovery_deferred=row.get('recovery_deferred',False),returncode=proc.returncode,time=time.time())
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        pending=[pool.submit(execute,item,5+i%2) for i,item in enumerate(cases)]
        for future in concurrent.futures.as_completed(pending):
            state['finished'].append(future.result())
            write(receipt,state)
    state['end']=time.time()
    write(receipt,state)


if __name__=='__main__':
    import fcntl
    if sys.argv[1:]==['--report']:
        result=report()
        write(BASE/'results/recovery-width12-measured-1206.json',result)
        print(json.dumps(result))
    else:
        with (BASE/'results/recovery-width12-trial.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run()
