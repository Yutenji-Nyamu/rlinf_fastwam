"""Replay each distinct Codex proposal once, from its recorded policy failure and teacher version."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import time

from size_dev_recovery import read, save
from size_runtime import AP, B, OUT, environment

ROOT = OUT / 'model-comparison-1208'
CONTROL = ROOT / 'teacher-control'


def replay(card, jobs):
    for seed, key, proposal, source, entry in jobs:
        folder = ROOT / 'physical' / f'{seed}-{key}'
        if (folder / 'result.json').exists():
            continue
        save(folder / 'entry.json', entry)
        save(folder / 'case-plan.json', proposal)
        start = time.time()
        command = [AP, '-uB', str(Path(__file__).resolve()), '--one', str(source), str(folder)]
        with (folder / 'native.log').open('ab') as log:
            try:
                code = subprocess.run(command, env=environment(card), cwd=B/'rpent', stdout=log,
                                      stderr=subprocess.STDOUT, timeout=1500).returncode
            except subprocess.TimeoutExpired:
                code = 124
        review = folder / 'case-review.json'
        success = (folder / 'native-success.json').is_file()
        save(folder / 'result.json', dict(seed=seed, key=key, success=success,
             physical=success or review.is_file(), reason=read(review)['reason'] if review.exists() else '',
             exit=code, seconds=round(time.time()-start, 1)))


def run(cards):
    CONTROL.mkdir(parents=True, exist_ok=True)
    for name in ('size_dev_teacher.py', 'size_runtime.py'):
        if not (CONTROL / name).exists():
            shutil.copy2(B/'ops'/name, CONTROL/name)
    items = read(OUT/'feedback/base/inputs.json')['items']
    jobs = {}
    for row in read(ROOT/'report.json')['rows']:
        plan = row.get('proposal', {})
        if not plan.get('retry'):
            continue
        seed = row['seed']
        key = '-'.join(map(str, (plan['block'],plan['arm'],plan['contact_id'],int(plan['use_seeded_slots']))))
        item = next(i for i in items if i['seed']==seed and not i['success'] and
                    any(Path(s).parent.name=='A' for s in i['origins']))
        source = next(Path(s) for s in item['origins'] if Path(s).parent.name=='A')
        jobs[seed,key] = (seed,key,plan,source,item['entry'])
    ordered = list(jobs.values())
    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        work = [pool.submit(replay, card, ordered[i::len(cards)]) for i,card in enumerate(cards)]
        for result in work:
            result.result()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cards', type=int, nargs='+', default=[6])
    parser.add_argument('--one', nargs=2, metavar=('SOURCE','CASE'))
    args = parser.parse_args()
    if args.one:
        import importlib.util
        spec = importlib.util.spec_from_file_location('size_dev_teacher', CONTROL/'size_dev_teacher.py')
        teacher = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = teacher
        spec.loader.exec_module(teacher)
        import size_dev_recovery
        pinned = importlib.util.spec_from_file_location('control_runtime', CONTROL/'size_runtime.py')
        runtime = importlib.util.module_from_spec(pinned)
        pinned.loader.exec_module(runtime)
        size_dev_recovery.TEACHER_VERSION = runtime.TEACHER_VERSION
        source, case = map(Path, args.one)
        size_dev_recovery.native_attempt(source, case, read(case/'entry.json'))
    else:
        run(args.cards)
