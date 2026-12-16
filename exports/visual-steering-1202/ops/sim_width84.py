"""Measure padding overhead with the fixed evaluation policy and actual observations.

No RPC, simulator, trainable state or formal output. B16 with new groupings is a
positive control. Only use smaller numerical widths for a numerical counterexample.
"""
from pathlib import Path
import sys,json,time
import numpy as np
from size_runtime import B,setting
from sim_image79 import device
from sim_cpu79 import save

TAG='fixed73-recenter-44500'


def examples(n):
    from sim_screen81 import location,SEEDS
    streams={k:[]for k in ('task','regrasp','recenter')}
    archive=location(TAG)
    # Round-robin across seeds, so first actions do not come from one trajectory.
    groups=[]
    for seed in SEEDS:
        p=archive/f'seed-{seed}'
        chunks=[json.loads(t)for t in (p/'chunks.jsonl').read_bytes().splitlines()]
        groups.append((seed,p,chunks))
    for j in range(max(len(r)for _,_,r in groups)):
        for seed,p,chunks in groups:
            if j>=len(chunks):continue
            v=chunks[j]
            route=v['route']
            dst=streams[route[0]]
            if len(dst)>=n:continue
            with np.load(p/f"input-{v['start']:04d}.npz")as f:
                req=dict(seed=seed,call=j+1,task='put_object_cabinet',noise_seed=v['noise_seed'],prompt_route=route)
                row=dict(main_images=f['model_head'][None],wrist_images=f['wrists'][None],states=f['state'][None],
                         extra_view_images=None,task_descriptions=[v['instruction']],_collection_request=req)
                dst.append((row,f['actions']))
        if all(len(v)>=n for v in streams.values()):break
    assert all(len(v)==n for v in streams.values())
    return streams


def diff(x,y):
    delta=np.abs(x-y)
    assert np.isfinite(delta).all()and delta.shape[1:]==(50,14)
    return dict(mismatched=int((delta!=0).any((1,2)).sum()),maximum=float(delta.max()),mean=float(delta.mean()),
                different_elements=int(np.count_nonzero(delta)))


def benchmark(out):
    import torch,cabinet_policy73 as cp
    from sim_screen81 import JOBS
    card=device()
    out.mkdir()
    samples=examples(16)
    t=time.monotonic()
    service=cp.policy(False)(JOBS/TAG,Path(setting('--pi05-rlinf-repo')),0,16,15,out/'batches.jsonl')
    report=dict(card=card,load_s=time.monotonic()-t,tag=TAG,tests={})
    for route,data in samples.items():
        rows=[a for a,b in data]
        reference=np.stack([b for a,b in data])
        def trial(width,size,order=None):
            cp.WIDTH=width
            ids=np.arange(len(rows))if order is None else order
            outputs=[]
            times=[]
            for j in range(0,len(ids),size):
                batch=[rows[i]for i in ids[j:j+size]]
                st=time.monotonic()
                res=service._predict_group(batch)
                times.append(time.monotonic()-st)
                outputs.extend([value['action']for value in res])
            return np.stack(outputs)[np.argsort(ids)],times
        control,warm=trial(16,16)
        item=report['tests'][route]=dict(archive=diff(control,reference),warmup_s=warm[0],cases=[])
        # Keep numerical width at 16 while changing membership/order; then change only the width.
        for width,size in [(16,16),(16,1),(16,8),(8,8),(4,4),(2,2),(1,1),(16,16)]:
            ids=np.roll(np.arange(len(rows))[::-1],3)
            actual,timing=trial(width,size,ids)
            check=diff(control,actual)
            record=dict(width=width,actual=size,seconds=timing,sum_s=sum(timing),diff=check,
                        median_s=float(np.median(timing)))
            item['cases'].append(record)
            print(route,width,size,round(sum(timing),3),check['mismatched'],round(check['maximum'],6),flush=True)
            save(out/'width.json',report)
    cp.WIDTH=16
    report.update(total_s=time.monotonic()-t,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    save(out/'width.json',report)
    service.close()


if __name__=='__main__':benchmark(Path(sys.argv[1]))
