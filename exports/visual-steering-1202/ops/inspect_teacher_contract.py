"""Read the executed code, exception line and last native action of each affected recovery."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_bytes())


def last_action(folder):
    path = folder / 'native_steps/teacher/steps.jsonl'
    if not path.is_file() or path.stat().st_size == 0:
        return 0, None
    with path.open('rb') as stream:
        for count, line in enumerate(stream, 1):
            pass
    return count, json.loads(line)['episode_status']['eval_success']


def main():
    root = Path(load(BASE/'collection-queue.json')['output'])
    breakdown = Counter()
    rows = []
    for path in root.glob('*/seed-*/recovery-0[1-3]/error.json'):
        if load(path).get('error') != "AttributeError: 'dict' object has no attribute 'data'":
            continue
        attempt, case = path.parent, path.parents[1]
        log = case / (attempt.name+'.log')
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size - 12000))
            trace = stream.read().decode(errors='replace')
        lines = re.findall(r'teacher_program\.executed\.py", line (\d+), in [^\n]+\n\s+([^\n]+)', trace)
        line = lines[-1][1].strip() if lines else ''
        actions, goal = last_action(attempt)
        meta = load(attempt/'teacher_program.executed.json')
        status = load(case/'done.json')
        breakdown['saved_native_goal_at_error' if goal else 'with_action' if actions else 'before_motion'] += 1
        rows.append(dict(task=case.parent.name, seed=status['seed'], attempt=attempt.name, line=line,
                         actions=actions, last_native_goal=goal, scene_status=status['status'],
                         deferred=status.get('recovery_deferred', False),
                         model=meta.get('model_configuration',{})))
    report = dict(attempts=len(rows), unique_cases=len({(r['task'],r['seed']) for r in rows}),
                  observed=breakdown, rows=sorted(rows,key=lambda r:(r['task'],r['seed'],r['attempt'])))
    (BASE/'results/teacher-contract-cases.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(attempts=report['attempts'],cases=report['unique_cases'],observed=breakdown)))


def current():
    """Count the new interface only when the worker recorded its version or ran the frozen-code retest."""
    root=Path(load(BASE/'collection-queue.json')['output'])
    totals=Counter()
    errors=Counter()
    examples=[]
    for pattern in ('*/seed-*/recovery-0[1-3]', '*/seed-*/recheck-interface-v1-recovery-0[1-3]'):
        for run in root.glob(pattern):
            source=run/'teacher_program.executed.json'
            if not source.is_file():
                continue
            meta=load(source)
            if meta.get('native_teacher_interface')!='mapping-data-v1' and not run.name.startswith('recheck-interface-v1'):
                continue
            status='executing'
            if (run/'receipt.json').is_file():
                rec=load(run/'receipt.json')
                status='native_success' if rec['successful_teacher_candidate'] else 'native_unsuccessful' if rec['has_corrective_action'] else 'zero_motion'
            elif (run/'error.json').is_file():
                status='program_error'
                errors[load(run/'error.json')['error'][:230]]+=1
            elif (run/'process-timeout.json').is_file():
                status='wall_timeout'
            totals[status]+=1
            if run.name.startswith('recheck-interface-v1') or status=='native_success':
                count,goal=last_action(run)
                reused = run.name.startswith('recheck-interface-v1-')
                sample = dict(task=run.parent.parent.name, seed=int(run.parent.name.split('-')[-1]),
                              run=run.name, status=status, actions=count, last_recorded_goal=goal,
                              model=meta.get('model_configuration', {}), generation_reused=reused)
                if reused:
                    original = run.parent / run.name.removeprefix('recheck-interface-v1-')
                    snapshots = [r / 'replay-entry-geometry.npz' for r in (original, run)]
                    if all(path.is_file() for path in snapshots):
                        with np.load(snapshots[0], allow_pickle=False) as a, np.load(snapshots[1], allow_pickle=False) as b:
                            sample['entry_equal'] = {k: bool(np.array_equal(a[k], b[k])) for k in
                                                     ('head', 'qpos_target14', 'left_tcp_pose', 'right_tcp_pose')}
                examples.append(sample)
    report=dict(time=datetime.now().astimezone().isoformat(timespec='seconds'),counts=totals,errors=errors,examples=examples)
    (BASE/'results/teacher-contract-rollout.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(counts=totals,errors=errors)))


if __name__ == '__main__':
    current() if sys.argv[1:]==['--current'] else main()
