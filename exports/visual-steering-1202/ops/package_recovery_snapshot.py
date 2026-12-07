"""Freeze genuine native-success repairs and losslessly shard their physical transitions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

BASE = Path('/data/chenyiteng/deployment-20261202/visual-steering56')
DATA = Path('/data2/chenyiteng/visual-steering-20261203/robotwin50')
STAGE = DATA/'releases/modelscope-recoveries-20261207'
HOLD = BASE/'DATA_CREATION_PAUSED.json'


def read(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.next')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)


def checksum(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def phase_rows(run, phase):
    path=run/'native_steps'/phase/'steps.jsonl'
    if not path.exists():return []
    return [json.loads(line) for line in path.open() if line.strip()]


def freeze():
    if not HOLD.exists():raise RuntimeError('Expected the data-creation pause')
    inventory=DATA/'releases/recovery-freeze-20261207.json'
    if inventory.exists():return read(inventory)
    episodes=[]
    for path in sorted((DATA/'natural-rollouts').glob('*/seed-*/done.json')):
        e=read(path)
        if e['status']!='recovered':continue
        run=Path(e['recovery_run']); original=read(path.parent/'policy/collection.json')
        final=read(run/'receipt.json')
        if (original['policy_status']['eval_success'] is not False
                or not final['successful_teacher_candidate'] or not final['final_status']['eval_success']):
            raise ValueError(path)
        phases=e['training_segments']
        if len(phases)!=1 or Path(phases[0]['run'])!=run or phases[0]['phases']!=['prefix_replay','teacher']:
            raise ValueError(phases)
        episodes.append(dict(task=e['task'],seed=e['seed'],run=str(run),case=str(path.parent)))
    dump(inventory,episodes)
    return episodes


def shard(item):
    import numpy as np
    task,seed,run=item['task'],item['seed'],Path(item['run'])
    rel=f'episodes/{task}/seed-{seed}.zip'
    dst=STAGE/rel
    saved=DATA/'releases/recovery-build-cache-20261207'/task/f'{seed}.json'
    if saved.is_file() and dst.is_file():
        prior=read(saved)
        if dst.stat().st_size==prior['bytes'] and prior['run']==str(run):return prior
    dst.parent.mkdir(exist_ok=True,parents=True)
    prefix,teacher=phase_rows(run,'prefix_replay'),phase_rows(run,'teacher')
    source=phase_rows(Path(item['case'])/'policy','policy')
    # The most recent restart owns each index in the append-only policy manifest.
    original={r['before_action_count']:r for r in source}
    if not teacher or not teacher[-1]['episode_status']['eval_success']:raise ValueError((task,seed,'terminal'))
    outcome=dict(task=task,seed=seed,initial_policy_success=False,intervention_success=False,native_success=True,
                 prefix_frames=len(prefix),repair_frames=len(teacher),frames=len(prefix)+len(teacher))
    entry=read(run/'ready-for-teacher.json') if (run/'ready-for-teacher.json').is_file() else read(run/'replay-entry.json')
    if entry['episode_status']['eval_success'] or entry['episode_status']['actual_seed']!=seed:raise ValueError((task,seed,'intervention'))
    data=[]
    with zipfile.ZipFile(dst.with_suffix('.partial'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for i,row in enumerate(prefix+teacher):
            phase=row['phase']; filename=row['arrays']; status=row['episode_status']
            if (Path(filename).name!=filename or row['action_type']!='qpos' or row['before_action_count']!=i or
                    status['actual_seed']!=seed or status['take_action_cnt']!=i+1):raise ValueError((task,seed,i))
            path=run/'native_steps'/phase/filename
            member=phase+'/'+filename
            if i in (0,len(prefix),len(prefix)+len(teacher)-1):
                with np.load(path,allow_pickle=False) as a:
                    if any(a[k].ndim!=3 or a[k].shape[-1]!=3 for k in ('head','left_wrist','right_wrist')):raise ValueError(path)
                    if any(a[k].shape!=(14,) for k in ('action14','qpos_target14','after_qpos_target14')):raise ValueError(path)
            z.write(path,member)
            raw=original[i] if phase=='prefix_replay' else row
            data.append(dict(frame=i,phase=phase,arrays=member,action_type='qpos',native_success=bool(status['eval_success']),
                             instruction=raw['instruction'],original_instruction=raw.get('original_instruction',row.get('original_instruction')),
                             instruction_source=raw.get('instruction_source'),requested_policy_guidance=raw.get('requested_policy_guidance') if phase=='prefix_replay' else None))
        z.writestr('steps.jsonl',''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in data))
        z.writestr('outcome.json',json.dumps(outcome))
    dst.with_suffix('.partial').replace(dst)
    result={**outcome,'path':rel,'bytes':dst.stat().st_size,'sha256':checksum(dst),'run':str(run)}
    dump(saved,result);print(f'{task}/{seed}: {result["frames"]} frames',flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    episodes=freeze()
    with ProcessPoolExecutor(max_workers=args.workers) as pool: results=list(pool.map(shard,episodes,chunksize=1))
    public=[{k:v for k,v in row.items() if k!='run'} for row in results]
    out=dict(episodes=public,tasks=dict(Counter(r['task'] for r in public)),trajectories=len(public),
             frames=sum(r['frames'] for r in public),prefix_frames=sum(r['prefix_frames'] for r in public),
             repair_frames=sum(r['repair_frames'] for r in public),trajectory_bytes=sum(r['bytes'] for r in public))
    dump(STAGE/'index.json',out)
    print(json.dumps({k:v for k,v in out.items() if k not in ('episodes','tasks')}),flush=True)


if __name__=='__main__':main()
