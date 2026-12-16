"""Recompute isolated lookahead from commands alone. Never read evaluation outcomes."""
import os, sys, time, json, gc
from pathlib import Path
import numpy as np
from cabinet_preview75 import api, predict
from cabinet_cache76 import fingerprint, key

def compute(root, shards, rank):
    sim=api()
    src=sim['EVALUATION']/'cabinet-fixed73-regrasp-46500-cabinet-train-origin192-v1/formal/A'
    seeds=sim['read'](sim['B']/'public/cabinet-train-origin192-v1.json')['seeds']
    for seed in seeds[rank::shards]:
        folder=src/f'seed-{seed}'
        dest=root/f'{seed}.json'
        if dest.is_file():continue
        # Use the times at which the router requested a preview, never a saved alert as its answer.
        calls=sim['read'](root.parent/'audit75'/f'{seed}.json')['checks']
        checks={x['start']:'carry' for x in calls}
        tape=[]
        cache={}
        for line in (folder/'chunks.jsonl').read_bytes().splitlines():
            c=json.loads(line)
            t=c['start']
            if t in (0,50) and c['route']==['task'] and not any(v['kind']=='push' and v['alert'] for v in cache.values()):checks[t]='push'
            if t>50 and t>max(checks): break
            with np.load(folder/f'input-{t:04d}.npz') as f:a=f['actions']
            if t in checks:
                plan=np.vstack((np.array(tape).reshape(-1,14),a))
                assert len(plan)==t+50
                mode=checks[t]
                begin=time.monotonic()
                rec=predict(sim,seed,plan,mode)
                seconds=time.monotonic()-begin
                # Compare fresh physics against independent evidence only after computation.
                if mode=='carry':
                    assert rec['alert']==next(x['alert']for x in calls if x['start']==t)
                else:
                    xyz=sim['read'](root.parent/'fall75'/f'fixed73-recenter-44500-{seed}.json')
                    if t==50 or rec['alert']: assert (rec['alert'] or [None,None])[-1]==xyz['cut'], (seed,t,rec,xyz)
                cache[key(mode,seed,plan)]=dict(entry=rec['entry'],alert=rec['alert'],seconds=seconds,at=t,kind=mode)
            tape.extend(a[:c['end']-t])
        assert sum(r['kind']=='carry' for r in cache.values())==len(calls)
        dest.write_text(json.dumps(dict(seed=seed,answers=cache)))
        gc.collect()
    os._exit(0)

def merge(root):
    bank=json.loads((Path(__file__).resolve().parents[1]/'public/cabinet-train-origin192-v1.json').read_bytes())
    cache={}
    for seed in bank['seeds']:
        item=json.loads((root/f'{seed}.json').read_bytes())
        assert item['seed']==seed and len(item['answers'])>=1
        assert cache.keys().isdisjoint(item['answers'])
        cache.update(item['answers'])
    import cabinet_cache76 as memo
    memo.INDEX=root/'memo.pending'
    memo.INDEX.write_text(json.dumps(dict(version=fingerprint(),answers=cache)))
    verify(root)
    memo.INDEX.replace(root/'memo.json')

def verify(root):
    from size_runtime import EVALUATION
    from cabinet_cache76 import index, lookup
    from collections import Counter
    counts=Counter()
    cost=[]
    elapsed=[]
    ref=EVALUATION/'cabinet-fixed73-regrasp-46500-cabinet-train-origin192-v1/formal/A'
    for seed in json.loads((Path(__file__).resolve().parents[1]/'public/cabinet-train-origin192-v1.json').read_bytes())['seeds']:
        folder=ref/f'seed-{seed}'
        entries={r['at']:r for r in json.loads((root/f'{seed}.json').read_bytes())['answers'].values()}
        with np.load(folder/'scorer.npz')as f:track=f['step_xyz_tcp_grip_qpos']
        tape=[]
        for line in (folder/'chunks.jsonl').read_bytes().splitlines():
            c=json.loads(line)
            t=c['start']
            if t>max(entries):break
            with np.load(folder/f'input-{t:04d}.npz')as f:a=f['actions']
            if t in entries:
                refrow=entries[t]
                xyz=track[t-1,1:7].reshape((2,3)) if t else np.asarray(json.loads((folder/'initial.json').read_bytes())['xyz'])
                plan=np.vstack((np.array(tape).reshape(-1,14),a))
                start=time.perf_counter()
                r=lookup(refrow['kind'],seed,plan,xyz)
                elapsed.append(time.perf_counter()-start)
                assert r==refrow,(seed,t,xyz,refrow)
                counts[refrow['kind']]+=1
                cost.append(r['seconds'])
                bad=plan.copy()
                bad[-1,-1]=np.nextafter(bad[-1,-1],np.inf)
                assert lookup(refrow['kind'],seed,bad,xyz) is None
                assert lookup(refrow['kind'],seed,plan,xyz+.000001) is None
            tape.extend(a[:c['end']-t])
    assert len(cost)==len(index())
    result=dict(counts=counts,total=len(cost),cpu_sum_s=sum(cost),ms_median=float(np.median(elapsed)*1000),
                ms_sum=sum(elapsed)*1000,changed_rejected=2*len(cost))
    print(json.dumps(result))
    (root/'verified.json').write_text(json.dumps(result))

if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2]=='merge':merge(root)
    else:compute(root,int(sys.argv[2]),int(sys.argv[3]))
