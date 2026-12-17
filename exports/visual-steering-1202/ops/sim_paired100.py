"""Paired native full episodes on the two drawer GPUs. Only allocator release differs.

Warm both B16 workers from the first wave's actual observations, then run the
same second-wave 48 seeds per card, including every deferred straggler.
Does not write in the training or original evaluation directories.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from sim_twin94_cache import TAG, CARDS, BANK, JOBS, ROOT, q, setting, gpu_env, child
from sim_twin94_cache import card5_plan, release_once, save

MODES={5:'control',6:'release'}


def examples(original, seeds):
    import numpy as np
    # First occurrence of each actual prompt path. Model width is always 16.
    groups={}
    for line in (original/'batches-g5.jsonl').read_bytes().splitlines():
        for req in json.loads(line)['requests']:
            key=tuple(req['prompt_route'])
            if key in groups or req['seed'] not in seeds:
                continue
            episode=original/f"seed-{req['seed']}"
            for chunk in map(json.loads,(episode/'chunks.jsonl').read_bytes().splitlines()):
                if chunk['noise_seed']!=req['noise_seed'] or chunk['route']!=list(key):
                    continue
                assert req['numerical_width']==16
                with np.load(episode/f"input-{chunk['start']:04d}.npz") as f:
                    row=dict(main_images=f['model_head'][None],wrist_images=f['wrists'][None],
                             states=f['state'][None],extra_view_images=None,
                             task_descriptions=[chunk['instruction']],
                             _collection_request={k:v for k,v in req.items() if k!='numerical_width'})
                    groups[key]=(row, f['actions'])
                break
    assert set(groups)=={('task',),('regrasp','task'),('recenter','task')}
    return list(groups.values())


def serve():
    import numpy as np
    import cabinet_policy73
    from size_policy_service import batched_pi05
    _,_,folder,mode,*args=sys.argv
    sys.argv[1:]=args
    ctrl=Path(folder)
    plan=q.read(ctrl/'warm.json')

    class Prepared(cabinet_policy73.policy(False)):
        def __init__(self,*args):
            super().__init__(*args)
            metrics=self.metrics
            self.metrics=ctrl/'warm.jsonl'
            samples=examples(Path(plan['source']),plan['seeds'])
            for _ in range(2):
                for obs,expected in samples:
                    pred=self.predict(obs)['action']
                    assert np.array_equal(pred,expected),'first-wave prompt replay drift'
            self.metrics=metrics
            (ctrl/'ping').touch()
            release_once(ctrl,mode)
    batched_pi05.BatchedPi05=Prepared
    batched_pi05.main()


def audit(out,seeds,original,card):
    from sim_screen81 import batch_members,trace,fingerprint
    batches=batch_members([out/f'batches-g{card}.jsonl'])
    changed=[]
    steps=calls=wins=0
    for seed in seeds:
        win,_,requests=trace(out/f'seed-{seed}','recenter')
        _,_,ref=trace(original/f'seed-{seed}','recenter')
        assert set(requests)<=batches
        actual=fingerprint(out,seed,'_all')
        if requests!=ref or actual['hash']!=fingerprint(original,seed,'_all')['hash']:
            changed.append(seed)
        steps+=actual['actions']
        wins+=int(win)
        calls+=len(requests)
    return dict(n=len(seeds),steps=steps,calls=calls,wins=wins,mismatch=changed)


def run(mode):
    from sim_screen81 import location, signature
    signature(TAG,'recenter')
    original=location(TAG)
    (warm,seeds),_=card5_plan()
    assert len(warm)==len(seeds)==48
    sample=examples(original,warm)
    assert all(t.shape==(50,14) for _,t in sample)
    if mode=='check':
        # Two deferred members were completed on the same GPU in a third wave.
        print('warmup', [r['_collection_request']['prompt_route'] for r,_ in sample])
        print('archive',audit(original,seeds,original,5))
        return
    assert mode=='paired'
    root=ROOT/f'te100-{time.time_ns()}'
    root.mkdir()
    print(root,flush=True)
    ports={c:53820+c for c in CARDS}
    assert not any(q.port_open(p)for p in ports.values())
    paths={c:root/str(c)/(TAG+BANK)/'formal/A' for c in CARDS}
    with ExitStack() as stack:
        services=[]
        for card in CARDS:
            out=paths[card]
            out.mkdir(parents=True)
            ctrl=root/str(card)
            save(ctrl/'warm.json',dict(source=str(original),seeds=warm))
            log=ctrl/'policy.log'
            cmd=[setting('--pi05-python'),'-Bu',Path(__file__).resolve(),'serve',ctrl,MODES[card],
                 '--model-path',JOBS/TAG,'--rlinf-repo',setting('--pi05-rlinf-repo'),
                 '--port',str(ports[card]),'--max-batch','16','--metrics',out/f'batches-g{card}.jsonl']
            services.append((ports[card],child(stack,cmd,log,gpu_env(card)),log))
        q.wait_services(services)
        records=[q.read(root/str(c)/'report.json')for c in CARDS]
        print('allocator',records,flush=True)
        def lane(card):
            start=time.monotonic()
            todo=seeds
            rows=[]
            while todo:
                r=q.wave(card,'A',todo,paths[card],JOBS/TAG,ports[card],None)
                assert r['completed'] and not(r['code'] or r['invalid'] or r['stalled'])
                assert set(r['completed'])<=set(todo)
                todo=[s for s in todo if s not in r['completed']]
                rows.append(r)
            return dict(seconds=time.monotonic()-start,waves=rows)
        with ThreadPoolExecutor(2) as pool:
            results=list(pool.map(lane,CARDS))
    for c,mem,r in zip(CARDS,records,results,strict=True):
        r.update(memory=mem,card=c,audit=audit(paths[c],seeds,original,c))
        print(c,r['seconds'],r['audit'],flush=True)
    save(root/'result.json',results)
    assert all(not r['audit']['mismatch'] for r in results)


if __name__=='__main__':
    if sys.argv[1]=='serve':
        serve()
    else:
        run(sys.argv[1])
