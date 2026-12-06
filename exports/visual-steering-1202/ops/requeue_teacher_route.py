"""Return pre-program service failures to the queue while preserving actual robot executions."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'inference'))
from natural_failure_pipeline import read, recovery_infrastructure_error, teacher_route_unavailable, write


def route_only_attempts(run, row, *, include_env_resets=False):
    if row.get('status') != 'natural_failure' or row.get('recovery_deferred') or not row.get('failure', {}).get('recoverable'):
        return []
    attempts=sorted(run.glob('recovery-[0-9][0-9]'))
    if not attempts or len(attempts) != row.get('recovery_attempt_budget'):
        return []
    if include_env_resets:
        return [p for p in attempts if recovery_infrastructure_error(p)]
    return attempts if all(teacher_route_unavailable(p) for p in attempts) else []


def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    selected=[]
    for path in sorted(args.root.glob('*/seed-*/done.json')):
        row=read(path);attempts=route_only_attempts(path.parent,row,include_env_resets=True)
        if not attempts:continue
        if args.apply:
            with (path.parent/'recovery-worker.lock').open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:continue
                if read(path)!=row:continue
                backup=path.parent/'recovery-routing-before-1206.json'
                if not backup.exists():write(backup,row)
                write(path,dict(row,recovery_deferred=True,recovery_attempt_budget=row['recovery_attempt_budget']-len(attempts),
                                recovery_outcome=recovery_infrastructure_error(attempts[-1]),time=time.time()))
        selected.append(dict(task=row['task'],seed=row['seed'],attempts=len(attempts)))
    print(json.dumps(dict(applied=args.apply,episodes=selected)))


if __name__=='__main__':main()
