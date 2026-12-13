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

WORK = B/'size-ranking-1207/cabinet-priority/regrasp-v1'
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
        start = starts['12']
        assert 0<=start<close<stop<check['handle']<pull<=lift<follow<top<check['release']<len(state)
        assert np.all(state[stop-1:top,6]<=.5)
        assert raw['spans']==[[0,len(state)]]
        spans=[[start,stop],[pull,top]]
        critical.append(dict(raw,spans=spans))
        rows.append(dict(episode=i,asset=params['{A}'],seed=desc['seed'],spans=spans,close=close,lift=lift,
                         follow=follow,starts=starts,frames=len(state),error=demo['state_alignment_max_error']))
    bank = read(BANK)
    train=Counter(r['asset'] for r in rows)
    counts=Counter()
    failures=Counter()
    pickup=Counter()
    events=[]
    from cabinet_slot1_review import run
    fault=run()
    failed={f['seed']:f['reason'] for f in fault['failures']}
    for seed in bank['seeds']:
        entry=bank['by_seed'][str(seed)]
        root=BASE/f'seed-{seed}'
        result,init=read(root/'result.json'),read(root/'initial.json')
        assert entry['text']==init['goal']==language[entry['training_episode']]['text']
        assert result['language_protocol']==bank['sha256'] and result['native_success']==(seed not in failed)
        assert np.max(np.abs(np.asarray(entry['initial_xyz'])-init['xyz']))<.002
        key=entry['episode_info']['{A}']
        counts[key]+=1
        if seed not in failed:continue
        failures[key]+=1
        if failed[seed] not in ('no_carry','no_pinch'):continue
        pickup[key]+=1
        with np.load(root/'scorer.npz')as d:
            m=d['step_xyz_tcp_grip_qpos']
        with np.load(WORK.parent.parent/'cabinet-cpu45/slot1-final'/f'{seed}.npz')as d:
            assert np.max(d['error'])==0
            bit=d['mask'][:,0,0]
        t=int(np.where(bit>0)[0][0]+1)
        close=int(np.where(m[:,13]<=.5)[0][0]+1)
        events.append(dict(seed=seed,asset=key,first_touch=t,close=close,lead=close-t))
    assets={key:[train[key],counts[key],failures[key],pickup[key]] for key in sorted(set(train)|set(counts))}
    cover={}
    for cm in ('6','10','12','14'):
        matched=[(e,r) for e in events for r in rows if e['asset']==r['asset']]
        margins=[r['close']-r['starts'][cm]-e['lead'] for e,r in matched]
        cover[cm]=dict(matched=len(margins),miss=sum(d<0 for d in margins),minimum_lead=min(margins),
                       median_lead=float(np.median(margins)))
    report=dict(protocol=bank['sha256'],assets=assets,unseen=sum(n for k,n in counts.items() if k not in train),
                contact=events,coverage=cover,windows=rows,
                critical_frames=sum(b-a for r in critical for a,b in r['spans']))
    save(WORK/'critical-audit.json',report)
    save(WORK/'clean-pools.json',dict(raw=official,critical=critical))
    return report


if __name__=='__main__':
    print(json.dumps(audit(),ensure_ascii=False))
