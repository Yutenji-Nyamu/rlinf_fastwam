"""Freeze the visual-data gates and stop only their owned episode, label and Codex processes."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

BASE = Path('/data/chenyiteng/deployment-20261202/visual-steering56')
HOLD = BASE / 'DATA_CREATION_PAUSED.json'
QUEUE = BASE / 'collection-queue.json'
GATE = BASE / 'ops/visual_priority_pipeline_1204.py'
WATCH = BASE / 'ops/collection_first_queue.py'
COLLECT = BASE / 'inference/parallel_natural_collection.py'
LABEL = BASE / 'ops/label_ready_collected.py'


def save(path, data):
    temp = path.with_name(path.name + '.next')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def table():
    result = {}
    for path in Path('/proc').glob('[0-9]*'):
        try:
            if path.stat().st_uid != os.getuid():
                continue
            stat = (path/'stat').read_text().rsplit(')', 1)[1].split()
            if stat[0] == 'Z':
                continue
            args = (path/'cmdline').read_bytes().decode(errors='replace').strip('\0').split('\0')
            result[int(path.name)] = dict(parent=int(stat[1]), start=int(stat[19]), state=stat[0],
                                          args=args, cwd=str((path/'cwd').resolve()))
        except (FileNotFoundError, PermissionError, ProcessLookupError, IndexError):
            continue
    return result


def runs(row, script):
    return any((Path(row['cwd'])/arg).resolve() == script for arg in row['args'][1:5]
               if arg.endswith('.py'))


def tree(rows, heads):
    members = set(heads)
    while True:
        children = {p for p, row in rows.items() if row['parent'] in members}
        if children <= members:
            return members
        members.update(children)


def send(pid, identity, sig):
    try:
        path = Path('/proc')/str(pid)
        if path.stat().st_uid == os.getuid() and int((path/'stat').read_text().rsplit(')',1)[1].split()[19]) == identity['start']:
            os.kill(pid, sig)
    except (FileNotFoundError, ProcessLookupError):
        pass


def session_calls(rows):
    return [pid for pid,r in rows.items() if any('codex' in Path(a).name.lower() for a in r['args'][:3])
            and (r['cwd'].startswith(str(BASE)+'/') or any(str(BASE) in a for a in r['args'][1:]))]


def inspect():
    rows = table()
    return dict(hold=HOLD.is_file(),
                gates={str(p):r['state'] for p,r in rows.items() if runs(r,GATE) or runs(r,WATCH)},
                data_workers=[p for p,r in rows.items() if runs(r,COLLECT) or runs(r,LABEL) or
                              runs(r,BASE/'inference/natural_failure_pipeline.py') or runs(r,BASE/'inference/behavior_recovery_smoke.py')],
                project_codex=session_calls(rows))


def pause():
    if HOLD.exists():
        print(json.dumps(inspect())); return
    rows = table()
    gates = {p for p,r in rows.items() if runs(r,GATE) or runs(r,WATCH)}
    collect = {p for p,r in rows.items() if runs(r,COLLECT) and str(QUEUE) in r['args']}
    labels = {p for p,r in rows.items() if runs(r,LABEL)}
    if not gates or not collect:
        raise RuntimeError('Verify the active project gate and exact collection plan before pausing')
    held = dict(paused_at=time.time(), gate_processes={str(p):rows[p]['start'] for p in gates},
                original_collection=str(QUEUE), label_was_live=bool(labels))
    save(HOLD,held)
    for pid in gates | collect | labels:
        send(pid,rows[pid],signal.SIGSTOP)
    current=table()
    members=tree(current,collect|labels)
    # Freeze just this process tree before gathering active cases. Nothing can issue another call.
    for _ in range(3):
        for p in members:
            if p in current:send(p,current[p],signal.SIGSTOP)
        time.sleep(.1)
        current=table()
        members.update(tree(current,members))
    cases=set()
    for pid in members:
        r=current.get(pid)
        if r and runs(r,BASE/'inference/natural_failure_pipeline.py') and '--plan' in r['args']:
            cases.add(str(Path(r['args'][r['args'].index('--plan')+1]).parent))
    held['interrupted_cases']=sorted(cases)
    held['processes_stopped']=len(members)
    held['codex_processes_in_tree']=len(set(session_calls(current)) & members)
    save(HOLD,held)
    # Active episode artifacts stay on disk. Coordinators are terminated first so no
    # vanished child can be mistaken for a finished/failed episode by a live dispatcher.
    for p in members:
        if p in current:
            send(p,current[p],signal.SIGTERM)
            send(p,current[p],signal.SIGCONT)
    time.sleep(3)
    after=table()
    lingering={p for p in members if p in current and p in after and current[p]['start']==after[p]['start']}
    for p in lingering:send(p,current[p],signal.SIGKILL)
    time.sleep(.5)
    held['stopped_tree_verified']=not any(p in table_cache and p in current and table_cache[p]['start']==current[p]['start']
                                           for table_cache in [table()] for p in members)
    extra=inspect()
    held['final_check']=extra
    save(HOLD,held)
    print(json.dumps({**extra,'captured_active_cases':len(cases),'stopped_tree_verified':held['stopped_tree_verified']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    if args.apply:pause()
    else:print(json.dumps(inspect()))
