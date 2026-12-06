"""Use recovery artifacts, GPU samples and native outcomes to measure this queue."""
import argparse
import collections
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

BASE=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
ROOT=Path('/data2/chenyiteng/visual-steering-20261203/robotwin50/natural-rollouts')


def read(path):
    return json.loads(path.read_bytes())


def stamp(path):
    return path.stat().st_mtime if path.is_file() else None


def summary(values):
    if not values:
        return {}
    values=sorted(values)
    return dict(n=len(values),mean=round(statistics.mean(values),2),p50=round(statistics.median(values),2),
                p95=round(values[int(.95*(len(values)-1))],2),max=round(values[-1],2))


def worker_processes():
    by_pid = {}
    live_attempts = set()
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            argv = [os.fsdecode(v) for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
        except OSError:
            continue
        for arg in argv:
            name = Path(arg).name
            if name not in ('env_server.py', 'batched_pi05.py', 'select_failure_entry.py',
                            'generate_teacher_program.py', 'behavior_recovery_smoke.py', 'natural_failure_pipeline.py'):
                continue
            by_pid[int(proc.name)] = name
            if name == 'behavior_recovery_smoke.py' and '--output-dir' in argv:
                live_attempts.add(Path(argv[argv.index('--output-dir') + 1]))
            break
    return by_pid, live_attempts


def sample(hours):
    now=time.time();start=now-hours*3600
    stage_seconds=collections.Counter();durations=collections.defaultdict(list)
    outcomes=collections.defaultdict(collections.Counter);recent=collections.Counter()
    input_chars=collections.defaultdict(list);examples=[]
    pid_kind, live_attempts = worker_processes()
    for done in ROOT.glob('*/seed-*/done.json'):
        case=read(done)
        if case['status'] not in ('recovered','natural_failure'):
            continue
        for n in range(1,4):
            first=done.parent/f'recovery-{n:02}'
            if not first.is_dir():
                continue
            init,ready,code,executed,finish,error=[stamp(first/f) for f in (
                'run.json','ready-for-teacher.json','teacher.json','teacher_program.executed.json','receipt.json','error.json')]
            end=finish or error
            if end is None and first not in live_attempts:
                continue
            meta=read(first/'teacher.json') if code else {}
            config=meta.get('model_configuration',{})
            role=(n,config.get('model','unknown'),config.get('effort','unknown'))
            if executed and end:
                passed=bool(finish and read(first/'receipt.json').get('successful_teacher_candidate'))
                counts=outcomes['/'.join(map(str,role))]
                counts['executed']+=1;counts['successful']+=passed
                if end>=start:
                    recent['executed']+=1;recent['saved']+=passed
                    if passed:
                        examples.append(dict(task=case['task'],seed=case['seed'],attempt=n,model=role[1],effort=role[2],
                            success=passed,seconds=[round(ready-init,1) if ready and init else None,
                            round(code-ready,1) if code and ready else None,round(end-executed,1)]))
            # Count worker-seconds actually overlapping this window, including unfinished attempts.
            for name,beg,next_time in [('init_and_prefix',init,ready),('generate_program',ready,code),
                                       ('execute_candidate',executed,end)]:
                if beg is None:continue
                stop=next_time or end or now
                if stop<start or stop<beg:continue
                stage_seconds[name]+=max(0,min(now,stop)-max(start,beg))
                if next_time and next_time>=start:
                    durations[name].append(next_time-beg)
            if ready and not code and end and end>=start:
                recent['ended_without_program']+=1
            if end and end>=start:
                src=BASE/'robotwin-source-cache/envs'/f"{case['task']}.py"
                if src.is_file():input_chars['task_source'].append(src.stat().st_size)
                feedback=done.parent/f'feedback-{n-1:02}.json'
                if n>1 and feedback.is_file():input_chars['previous_attempt'].append(feedback.stat().st_size)
    gpu={g:{'used_gib':[],'util':[]} for g in ('5','6')}
    with (ROOT/'parallel-runtime/gpu.jsonl').open('rb') as f:
        f.seek(max(0,os.fstat(f.fileno()).st_size-int((hours*3600+200)*450)))
        if f.tell():f.readline()
        for line in f:
            try:r=json.loads(line)
            except ValueError:continue
            if r['time']<start:continue
            for g,stats in gpu.items():
                val=r['gpus'][g];stats['used_gib'].append(val['used_mib']/1024);stats['util'].append(val['utilization'])
    active=collections.Counter(pid_kind.values())
    apps=collections.defaultdict(list)
    command=['nvidia-smi','-i','5,6','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits']
    for line in subprocess.check_output(command,text=True).splitlines():
        parts=[x.strip() for x in line.split(',')]
        if len(parts)==2 and parts[0].isdigit() and int(parts[0]) in pid_kind and parts[1].isdigit():
            apps[pid_kind[int(parts[0])]].append(round(int(parts[1])/1024,2))
    denom=sum(stage_seconds.values())
    return dict(time=time.strftime('%Y-%m-%d %H:%M:%S %z'),hours=hours,completed_attempts=dict(recent),
        stage_seconds={k:round(v) for k,v in stage_seconds.items()},
        percent_of_measured_slot_time={k:round(100*v/denom,1) for k,v in stage_seconds.items()} if denom else {},
        duration_seconds={k:summary(v) for k,v in durations.items()},executed_outcomes=dict(outcomes),
        gpu={g:{k:summary(v) for k,v in stats.items()} for g,stats in gpu.items()},active_own_processes=dict(active),
        memory_gib_per_own_process={k:summary(v) for k,v in apps.items()},
        input_bytes={k:summary(v) for k,v in input_chars.items()},examples=examples[-10:])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--hours',type=float,default=1);parser.add_argument('--out',type=Path)
    args=parser.parse_args();report=sample(args.hours)
    if args.out:args.out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
