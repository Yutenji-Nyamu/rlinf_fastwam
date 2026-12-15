"""Drawer critical windows and split audit. The original LeRobot episodes are read only."""
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from cabinet_experiment import DATA, TASK, LANG, read, save, BANK
from size_runtime import B, EVALUATION

sys.path[:0] = [str(B/'data'),str(B/'training')]
from robotwin50_native import load_native
from size_pools import raw_manifest

WORK = B/'size-ranking-1207/cabinet-priority/recenter-v1'
BASE = EVALUATION/'cabinet-slot1-final-cabinet-train-origin192-v1/formal/A'


def audit():
    source = next(x for x in read(DATA/'source_manifest.json')['sources'] if x['name']==TASK)
    official = raw_manifest(TASK)['raw']
    language = read(LANG)
    with zipfile.ZipFile(source['native_archive']) as zf:
        assets = json.loads(zf.read('aloha-agilex_clean_50/scene_info.json'))
    assert len(language)==len(official)==50
    rows, critical = [], []
    for i,(desc,raw) in enumerate(zip(language,official)):
        params = assets[f'episode_{i}']['info']
        assert desc['params']==params and desc['episode']==i and params['{a}']=='left'
        tab = pq.read_table(Path(raw['root'])/f'data/chunk-000/episode_{i:06d}.parquet',
                            columns=['observation.state','action'])
        state = np.stack(tab['observation.state'].to_pylist())
        action = np.stack(tab['action'].to_pylist())
        demo = load_native(source,i,state,action)
        pos = demo['arms']['left']['tcp'][demo['indices'],:3]
        check = read(WORK.parent/f'review-v2/episode_{i:06d}.json')
        close = int(np.flatnonzero(state[:,6]<=.5)[0])
        assert close==check['segments'][0]['stop'] and check['object']==params['{A}']
        # End effector distance to this demonstration's own grasp, before first closure.
        dist = np.linalg.norm(pos[:close]-pos[close],axis=1)
        starts = {str(cm):int(np.flatnonzero(dist<=cm/100)[0]) for cm in (6,10,12,14)}
        stop = int(np.flatnonzero(state[:,6]<=.2)[0])+3
        lift = check['lift']
        pull = check['segments'][2]['start']
        follow = close+int(np.flatnonzero(pos[close:,2]-pos[close,2]>=.04)[0])
        # Include the upward motion, stopping before the horizontal carry.
        top = close+int(np.flatnonzero(pos[close:,2]-pos[close,2]>=.12)[0])
        # Keep the continuous transport, final approach and opening, including their original controls.
        release=check["release"]
        start=max(pull,close+int(np.flatnonzero(pos[close:,2]-pos[close,2]>=.08)[0]))
        end=release+int(np.flatnonzero(state[release:,6]>.8)[0])+1
        assert close<start<release<end<=len(state) and np.all(state[start:release-2,6]<.5),(i,start,release,end)
        spans=[[start,end]]
        critical.append(dict(raw,spans=spans))
        rows.append(dict(episode=i,asset=params['{A}'],seed=desc['seed'],spans=spans,close=close,lift=lift,
                         release=release,frames=len(state),error=demo['state_alignment_max_error']))
    print('clean',len(rows),sum(y-x for row in rows for x,y in row['spans']))
    save(WORK/'clean-pools.json',dict(raw=official,critical=critical))
    save(WORK/'expert-cuts.json',rows)
if __name__=='__main__':audit()
