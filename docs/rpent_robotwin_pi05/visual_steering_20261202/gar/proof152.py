"""Export only per-stage timings, equality results, public digests and selected audit metrics."""
from pathlib import Path
import json,statistics,collections,sys
import numpy as np
M=Path(__file__).resolve().parent
G=M.parent;W=G/'handoff152'
read=lambda p:json.loads(p.read_bytes())
def clean(r):
    return {k:r[k] for k in ('option','times','losses','hashes','allocated','reserved','warm','median','equal') if k in r}
def record():
    rows=read(M/'measure152.json')
    ref=read(M/'reference152.json') if (M/'reference152.json').exists() else None
    pub=read(M/'public152.json');vol=read(M/'volume152.json')
    assert pub['complete'] and pub['starts']==vol['starts']==4704 and len(pub['files'])==6
    assert all(r['anonymous'] for r in pub['files'].values())
    sm=max(W.glob('smoke-*'))
    root=sm/'runtime-global_step_48000'
    scores=read(root/'measured152.json')['scores']
    v=read(root/'verified.json')
    clips=[];cases=0;counts=collections.Counter()
    for f in sorted(sm.glob('rollouts/*/formal/A/seed-*/input-0000.npz')):
        seed=int(f.parent.name.split('-')[-1])
        with np.load(f)as z,np.load(M/f'frames152/{seed}-fast.npz')as a:
            assert np.array_equal(a['rgb'][0,0],z['model_head'])
            assert np.array_equal(a['rgb'][0,1:],z['wrists'])
        assert (f.parent/'review142.mp4').stat().st_size>0 and (f.parent/'executed142.npz').exists()
        chunks=[json.loads(ln) for ln in (f.parent/'chunks.jsonl').read_bytes().splitlines()]
        for c in chunks:
            audit=c['gar_audit']
            counts[str(audit['branches'])]+=1
        clips.append(dict(seed=seed,channel=chunks[0]['gar']['channel'],calls=len(chunks),done=chunks[-1]['end']))
    assert len(clips)==8
    from style_eval152 import D,OPS
    sys.path.insert(0,str(D))
    from eval142 import bind
    audit,_=bind(OPS)
    checked={}
    for s in scores:
        channel=s['channel']
        cases=[r for r in clips if r['channel']==channel]
        assert len(cases)==2
        folder,=sm.glob(f"rollouts/style{channel}-*/formal/A")
        bank={'seeds':[r['seed']for r in cases]}
        actual=audit.audit_guidance(folder,bank,5,sum(r['calls']for r in cases))
        checked[str(channel)]=actual['reaction']
    widths=[read(f)for f in sorted(sm.glob('rollouts/*/formal/A/*.width152.json'))]
    assert len(widths)==2 and all(all('error' not in x for x in rows)for rows in widths)
    res=dict(reactive=checked,base=48000,steps=50000,save_every=500,settings=read(M/'speed152.json'),probes=[clean(r)for r in rows],
             receipt=pub,smoke=dict(samples=clips,results=scores,first_views_equal=8,branches=counts,
                 widths=widths,load_s=v['load_s'],total_s=v['total_s'],reports=v['reports']))
    if ref:
        res['paired']={**ref,'reference':clean(ref['reference'])}
        res['paired']['same_first_loss']={r['option']:all(a[0]==b[0]for a,b in zip(r['losses'],ref['reference']['losses']))for r in rows if 'losses'in r}
    assert 'Counts verified' in (M/'telemetry152.py.log').read_text()
    assert (M/'cfgcheck152.py.log').read_text().strip().endswith('width152 1144 fallback passed')
    res['checks']=dict(counter_draws=96000,service=22,adaptive_width=1144,bad_row_kept_16=True)
    text=json.dumps(res,allow_nan=False,indent=1)
    def local(x):
        if isinstance(x,dict):return any(local(k) or local(v)for k,v in x.items())
        if isinstance(x,list):return any(map(local,x))
        return isinstance(x,str) and (Path(x).is_absolute() or 'file://' in x)
    assert not local(res)
    (M/'proof152.json').write_text(text)
    print('verified',res['settings'],res['smoke']['branches'],res.get('paired',{}).get('verified'),len(text))
if __name__=='__main__':record()
