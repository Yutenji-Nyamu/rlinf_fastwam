"""Read the paused ledger, including unfinished physical actions, without launching a worker."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from package_recovery_snapshot import BASE, DATA, HOLD, dump, phase_rows, read


def main():
    paused=read(HOLD)
    by_task=defaultdict(Counter)
    for done in (DATA/'natural-rollouts').glob('*/seed-*/done.json'):
        rec=read(done)
        by_task[rec['task']][rec['status']]+=1
    reviewed=defaultdict(Counter)
    for p in (DATA/'collected-random-review-1206').glob('*/finished.json'):
        item=read(p)
        label_task=item.get('task') or read(p.parent/'selected.json')['episodes'][0]['task']
        reviewed[label_task][item['status']]+=1
    pending=[]
    for name in paused['interrupted_cases']:
        case=Path(name);row=read(case/'done.json')
        attempts=[]
        for run in sorted(case.glob('recovery-*')):
            if not run.is_dir() or not run.name.partition('-')[2].isdigit():continue
            prefix=phase_rows(run,'prefix_replay');teacher=phase_rows(run,'teacher')
            receipt=run/'receipt.json'
            attempts.append(dict(name=run.name,receipt=receipt.is_file(),prefix_frames=len(prefix),repair_frames=len(teacher),
                                 observed_terminal=bool(teacher and teacher[-1]['episode_status']['eval_success']),
                                 saved_program=any((run/n).is_file() for n in ('teacher_program.executed.py','teacher.py'))))
        pending.append(dict(task=row['task'],seed=row['seed'],status=row['status'],attempts=attempts))
    dump(BASE/'results/data-freeze-by-task-1207.json',dict(paused_at=paused['paused_at'],
         tasks=[dict(task=k,recorded=sum(v.values()),outcomes=dict(v),reviewed=dict(reviewed[k])) for k,v in sorted(by_task.items())],
         interrupted=pending))
    print(json.dumps(dict(tasks=len(by_task),interrupted=len(pending),unregistered_native_success=[
         (r['task'],r['seed'],a['name']) for r in pending for a in r['attempts'] if a['observed_terminal'] and r['status']!='recovered'])))


if __name__=='__main__':main()
