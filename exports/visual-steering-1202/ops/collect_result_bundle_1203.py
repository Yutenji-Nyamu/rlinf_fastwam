"""Bundle selected real inputs/results for the local reading page."""
import hashlib, importlib.util, json, tarfile
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
spec=importlib.util.spec_from_file_location('bench',b/'training/summarize_benchmark.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
summaries=[m.summarize(b/f'training/runs/benchmark1203-micro{k}') for k in [1,2,4,8]]
(b/'results/benchmark-1203.json').write_text(json.dumps(summaries,indent=2))
follow={}
for side in ['left','right']:
    r=b/f'results/marker-follow-{side}-1203'
    follow[side]={name:json.loads((r/(name+'.json')).read_text()) for name in ['request','receipt','final']}
    follow[side]['initial_png_sha256']=hashlib.sha256((r/'initial-head.png').read_bytes()).hexdigest()
    follow[side]['actual_first_rpc']=json.loads((r/'policy_inputs/call-000001.json').read_text())
    assert follow[side]['actual_first_rpc']['effective_instruction']==[follow[side]['request']['instruction']]
assert follow['left']['request']['instruction']==follow['right']['request']['instruction']
assert follow['left']['initial_png_sha256']==follow['right']['initial_png_sha256']
(b/'results/marker-follow-1203.json').write_text(json.dumps(follow,indent=2))
with tarfile.open(b/'results/reading-results-1203.tar','w') as archive:
    for name in ['marker-follow-left-1203','marker-follow-right-1203','recovery-1203-02','monitor-1203-01']:
        r=b/'results'/name
        for p in r.glob('*'):
            if p.is_file() and p.suffix in {'.png','.json','.py'}:
                archive.add(p,arcname=f'{name}/{p.name}')
        for p in sorted((r/'policy_inputs').glob('*.npz'))[:1]:
            archive.add(p,arcname=f'{name}/policy_inputs/{p.name}')
        for p in sorted((r/'policy_inputs').glob('*.json'))[:1]:
            archive.add(p,arcname=f'{name}/policy_inputs/{p.name}')
    for p in [b/'results/benchmark-1203.json',b/'results/marker-follow-1203.json',
              b/'formal-queue.json', b/'results/marker-224-actual/marker-224-openpi.json']:
        archive.add(p,arcname=p.name)
print(json.dumps(dict(bundle=str(b/'results/reading-results-1203.tar'),
    benchmarks=[{k:s[k] for k in ['micro_batch_size','mean_seconds','samples_per_second']} for s in summaries],
    follow={s:dict(initial_sha256=v['initial_png_sha256'],receipt=v['receipt']) for s,v in follow.items()})))
