"""Review finished positive trajectories while the simulator is still recovering failures."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import fcntl
import json
import os
import time

from random_collected_review import DATA, OUT, dump, process, read


def ready_cases():
    reserved = set()
    for name in ('draw.json', 'followup-draw.json', 'contact-audit-draw.json', 'repeated-scan-review.json',
                 'recovery-fix-sample.json', 'mug-recovery-sample.json', 'official-recovery-samples.json'):
        if (OUT / name).is_file():
            reserved.update(row['name'] for row in read(OUT / name)['draw'])
    groups = defaultdict(deque)
    for path in sorted((DATA / 'natural-rollouts').glob('*/seed-*/done.json')):
        case = read(path)
        status = case['status']
        if status not in ('natural_success', 'recovered') or len(case.get('training_segments', [])) != 1:
            continue
        name = f"{status}-{case['task']}-{case['seed']}"
        if name not in reserved:
            groups[case['task'], status].append((name, path))
    # Interleave tasks and outcomes so an early inspection covers more of the dataset.
    while groups:
        for key in list(groups):
            yield groups[key].popleft()
            if not groups[key]:
                del groups[key]


def label_one(item):
    name, path = item
    case = read(path)
    root = OUT / name
    root.mkdir(exist_ok=True)
    if not (root / 'selected.json').exists():
        dump(root / 'selected.json', dict(complete=True, episodes=[case]))
    row = dict(name=name, task=case['task'], seed=case['seed'], status=case['status'])
    return process(row, build_joint=False)


def main():
    if (Path(__file__).resolve().parents[1]/'DATA_CREATION_PAUSED.json').is_file():
        return
    OUT.mkdir(exist_ok=True)
    with (OUT / 'ready-labels.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        candidates = deque(ready_cases())
        completion = DATA / 'natural-rollouts' / 'COLLECTION_COMPLETE.json'
        status = dict(pid=os.getpid(), start=time.time(), workers=2, queued=len(candidates),
                      reviewed=0, needs_attention=0, running=[])
        receipt = OUT / 'ready-labels.json'
        with ThreadPoolExecutor(max_workers=2) as pool:
            while candidates and not completion.is_file():
                batch = [candidates.popleft() for _ in range(min(2, len(candidates)))]
                status.update(running=[i[0] for i in batch], queued=len(candidates), time=time.time())
                dump(receipt, status)
                pending = {pool.submit(label_one, item): item[0] for item in batch}
                for future in as_completed(pending):
                    name = pending[future]
                    try:
                        proof = future.result()
                        status['reviewed'] += 1
                        print(json.dumps(dict(name=name, frames=proof['frames'], reviewed=True)), flush=True)
                    except Exception as error:
                        status['needs_attention'] += 1
                        print(json.dumps(dict(name=name, error=str(error))), flush=True)
                    status['running'].remove(name)
                    status['time'] = time.time()
                    dump(receipt, status)
        status.update(phase='formal_handoff' if completion.is_file() else 'ready_snapshot_finished', time=time.time())
        dump(receipt, status)


if __name__ == '__main__':
    main()
