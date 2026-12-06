"""Draw finished production seeds by outcome and task, then use the expert data pipeline."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

BASE = Path('/data/chenyiteng/deployment-20261202/visual-steering56')
DATA = Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
OUT = DATA / 'collected-random-review-1206'
PY = '/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python'
SDK = '/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin'


def read(path):
    return json.loads(path.read_text())


def dump(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def select(followup=False):
    manifest = OUT / ('followup-draw.json' if followup else 'draw.json')
    if manifest.exists():
        return read(manifest)
    groups = {'natural_success': {}, 'recovered': {}}
    seen = {('beat_block_hammer', 100024), ('grab_roller', 100047), ('place_container_plate', 100028),
            ('place_container_plate', 100005), ('click_bell', 100000), ('stack_blocks_three', 100000)}
    if followup:
        seen.update((r['task'],r['seed']) for r in read(OUT/'draw.json')['draw'])
    reviewed_runs={r['source_run'] for prior in DATA.glob('natural-*/source_manifest.json') for r in read(prior).get('lineage',[]) if 'source_run' in r}
    for path in sorted((DATA / 'natural-rollouts').glob('*/seed-*/done.json')):
        r = read(path)
        segments=r.get('training_segments',[])
        if r['status'] in groups and (r['task'], r['seed']) not in seen and segments and all(s['run'] not in reviewed_runs for s in segments):
            groups[r['status']].setdefault(r['task'], []).append(r)
    random_seed = 20261207 if followup else 20261206
    rng = random.Random(random_seed)
    draw = []
    for status, tasks in groups.items():
        size = (8 if status=='natural_success' else 4) if followup else 3
        for task in rng.sample(sorted(tasks), min(size,len(tasks))):
            row = rng.choice(tasks[task]); name = f'{status}-{task}-{row["seed"]}'
            run = OUT / name; run.mkdir(exist_ok=True)
            dump(run / 'selected.json', dict(complete=True, episodes=[row]))
            draw.append(dict(name=name, task=task, seed=row['seed'], status=status))
    result = dict(time=time.time(), random_seed=random_seed, method='sample distinct tasks, then one eligible completed seed per task per outcome', draw=draw)
    dump(manifest, result)
    return result


def process(row, *, build_joint=True):
    root = OUT / row['name']; task = row['task']; op = BASE / 'data'
    label_path=root/'annotations'/task/'episode_000000.json'
    receipt=root/'target-review-1205'/task/'episode_000000.json'
    prior=read(root/'finished.json') if (root/'finished.json').exists() else None
    if prior and label_path.is_file() and receipt.is_file():
        if str(op) not in sys.path:sys.path.insert(0,str(op))
        from review_versions import review_is_current
        config=read(root/'source_manifest.json')['sources'][0]
        label=read(label_path);label_hash=hashlib.sha256(label_path.read_bytes()).hexdigest()
        previous_hash=prior.get('label_sha256') if label.get('execution_contact_version') else prior.get('label_sha256',label_hash)
        joint_ready = not build_joint or (root/prior.get('joint_directory','joint')/'meta/info.json').exists()
        if review_is_current(read(receipt),label,config) and previous_hash==label_hash and joint_ready:
            return prior
    env = {**os.environ, **read(BASE / 'inference-environment.json'), 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    env.pop('CODEX_SERVICE_TIER', None)
    def call(args, log):
        subprocess.run(args, cwd=BASE/'rpent', env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (root/'batch.log').open('a') as log:
        if not (root/'source_manifest.json').exists():
            call([PY,'-Bu',str(op/'prepare_collected_successes.py'),'--collection',str(root/'selected.json'),'--expert-manifest',str(DATA/'source_manifest.json'),'--output',str(root)],log)
        if not label_path.is_file() or not receipt.is_file() or read(receipt).get('status')!='reviewed':
            call([PY,'-Bu',str(op/'reuse_collected_reviews.py'),str(root),str(OUT),'--showcases-only'],log)
        if not label_path.exists():
            command=[SDK+'/bin/python','-Bu',str(op/'robotwin50_annotate.py'),'--root',str(root),'--source-cache',str(BASE/'robotwin-source-cache'),'--tasks',task,'--workers','1']
            history=root/'annotation-job.jsonl'
            if history.exists():
                previous=[json.loads(v) for v in history.read_text().splitlines() if v.strip()]
                if previous and previous[-1].get('status')=='error':
                    feedback=root/'retry-case.json'
                    dump(feedback,[dict(task=task,episode=0,error=previous[-1]['error'])])
                    command+=['--resume-evidence','--request-list',str(feedback)]
            call(command,log)
        if not label_path.exists():
            raise ValueError('missing phase annotation')
        entry = 'import sys,runpy;sys.path.append('+repr(SDK+'/lib/python3.11/site-packages')+');runpy.run_path('+repr(str(op/'review_destination_points.py'))+",run_name='__main__')"
        call([PY,'-Bu','-c',entry,'--root',str(root),'--workers','1','--tasks',task],log)
        rc=read(root/'target-review-1205'/task/'episode_000000.json')
        if rc['status']!='reviewed':
            raise ValueError('review '+str(rc.get('status')))
        label_hash=hashlib.sha256(label_path.read_bytes()).hexdigest()
        if not build_joint:
            request=read(root/'requests'/task/'episode_000000.json')
            result=dict(**row,frames=request['frame_count'],review=rc['status'],label_sha256=label_hash,labels_only=True)
            dump(root/'finished.json',result)
            return result
        joint_name='joint-'+label_hash[:16] if (root/'joint').exists() else 'joint'
        call([PY,'-Bu',str(op/'robotwin50_pipeline.py'),'build','--manifest',str(root/'source_manifest.json'),'--annotations',str(root/'annotations'),'--output',str(root/joint_name),'--resume'],log)
    result = dict(**row, frames=read(root/joint_name/'meta/info.json')['total_frames'], review=rc['status'],
                  joint_directory=joint_name,label_sha256=label_hash)
    dump(root/'finished.json', result)
    return result


if __name__ == '__main__':
    args=argparse.ArgumentParser();args.add_argument('--launch',action='store_true');args.add_argument('--followup',action='store_true');args=args.parse_args()
    OUT.mkdir(exist_ok=True); chosen=select(args.followup)['draw']
    if args.launch:
        import fcntl
        lock=(OUT/'launch.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX)
        path=OUT/('followup-pid.json' if args.followup else 'pid.json')
        if path.exists():
            pid=read(path)['pid']; cmd=Path(f'/proc/{pid}/cmdline')
            if cmd.exists() and str(Path(__file__).name).encode() in cmd.read_bytes():
                print(json.dumps(dict(pid=pid,draw=chosen)));sys.exit()
        with (OUT/'batch.log').open('a') as log:
            cmd=[sys.executable,'-Bu',__file__]+(['--followup'] if args.followup else [])
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        dump(path,dict(pid=proc.pid)); print(json.dumps(dict(pid=proc.pid,draw=chosen)));sys.exit()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        pending={pool.submit(process,r):r for r in chosen}
        for f in concurrent.futures.as_completed(pending):
            try: print(json.dumps(f.result()),flush=True)
            except Exception as exc: print(json.dumps(dict(name=pending[f]['name'],error=str(exc))),flush=True)
