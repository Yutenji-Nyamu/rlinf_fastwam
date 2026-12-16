"""Overlap independent drawer teacher episodes on cards 5 and 6, without sharing state."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cabinet_iteration75 as it

LIVE=it.ROOT
STAGE=LIVE.parent/'teacher-prefetch76'
TARGETS=it.targets()

def worker(card,work):
    env=it.environment(card)
    assert card in (5,6) and int(env['CUDA_VISIBLE_DEVICES'])==card
    assert it.read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==card
    for phase,seed in work:
        case=LIVE/phase/f'seed-{seed}'
        status=it.read(LIVE.parents[1]/'queue.json')
        if status['stage']!='cabinet_capture75':break
        if case.exists() or (case.parent/'collection.json').exists():continue
        print('start',time.time(),phase,seed,card,flush=True)
        it.capture(phase,seed,card)
        src=STAGE/phase/case.name
        if (src/'chosen.json').exists() and not case.exists() and not (case.parent/'collection.json').exists():
            directory=it.read(src/'chosen.json')['directory']
            v=it.read(src/directory/'success.json')
            assert v['native_success'] and v['seed']==seed and v['max_state_error']<1e-5
            case.parent.mkdir(parents=True,exist_ok=True)
            try:src.rename(case)
            except OSError:
                if not case.exists():raise
                continue
            print('verified',phase,seed,v['stop'],time.time(),flush=True)
        else:print('kept separate',phase,seed,flush=True)

if __name__=='__main__':
    assert it.read(LIVE/'request.json')['targets']==TARGETS
    assert tuple(it.q.CARDS)==(5,6)
    work=[(phase,seed)for phase in ('retry75','prevent75')for seed in TARGETS[phase]]
    # Use exactly the official candidate order and receipt checks for each independent seed.
    it.ROOT=STAGE
    original=it.options
    def candidates(phase,seed):
        for opt in original(phase,seed):
            if (LIVE/phase/f'seed-{seed}').exists() or (LIVE/phase/'collection.json').exists():break
            if it.read(LIVE.parents[1]/'queue.json')['stage']!='cabinet_capture75':break
            yield opt
    it.options=candidates
    with ThreadPoolExecutor(4) as pool:
        tasks=[pool.submit(worker,5+j%2,work[j::4])for j in range(4)]
        for t in tasks:t.result()
    print('done',flush=True)
