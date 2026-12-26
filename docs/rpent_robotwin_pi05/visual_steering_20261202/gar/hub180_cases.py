"""Audit formal rollouts and build a seed-level CSV without rendering new video."""
import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np


def rows(folder):
    manifest=json.loads((folder/'groups.json').read_bytes())
    for name, summary in manifest['rows'].items():
        with zipfile.ZipFile(folder/name) as z:
            meta=json.loads(z.read('group.json'))
            keys=sorted((k for k in z.namelist() if k.endswith('/result.json')),key=lambda k:int(k.split('seed-')[1].split('/')[0]))
            assert len(keys)==summary['n']==192
            for key in keys:
                directory=key[:-len('result.json')]
                result=json.loads(z.read(key))
                video=json.loads(z.read(directory+'review142.json'))
                events=[json.loads(line) for line in z.read(directory+'reaction.jsonl').splitlines()]
                ts=video['actual_rgb_steps']
                assert ts[0]==0 and ts[-1]==result['steps'] and len(ts)==result['calls']+1
                assert len(video['frame_steps'])==video['frames']
                assert video['video_bytes']==z.getinfo(directory+'review142.mp4').file_size
                with np.load(io.BytesIO(z.read(directory+'executed142.npz')),allow_pickle=False) as a:
                    assert a['issued14'].shape==(result['steps'],14)
                    for field in ('known14','guide14','object_xyz','drawer_xyz','handle_xyz','left_tcp_xyz','right_tcp_xyz','grip'):
                        assert len(a[field])==result['steps']
                for t in ts[:-1]:
                    with np.load(io.BytesIO(z.read(directory+f'input-{t:04d}.npz')),allow_pickle=False) as a:
                        assert a['actions'].shape==(100,14)
                        assert {'head','model_head','wrists','state'}<=set(a.files)
                yield dict(step=meta['step'],style=meta['style'],seed=result['seed'],
                           success=int(result['native_success']),actions=result['steps'],calls=result['calls'],
                           real_rgb_times=len(ts),video_frames=video['frames'],trace_stride=video['trace_stride'],
                           preview_errors=sum((e.get('decision') or {}).get('reason')=='preview_error' for e in events),
                           volume=name)


def audit(folder,target):
    table=list(rows(folder))
    assert len(table)==2304
    assert len({(r['seed'],r['style'],r['step']) for r in table})==len(table)
    for col in ('success','actions','calls','real_rgb_times','video_frames','preview_errors'):
        print(col,sum(r[col]for r in table))
    print('trace_stride',Counter(r['trace_stride']for r in table))
    print('preview errors by seed',Counter(r['seed']for r in table if r['preview_errors']))
    with target.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=table[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(table)


if __name__=='__main__':
    audit(Path('/data2')/Path.home().name/'gar180-eval',Path(__file__).resolve().parent/'hub180_cases.csv')
