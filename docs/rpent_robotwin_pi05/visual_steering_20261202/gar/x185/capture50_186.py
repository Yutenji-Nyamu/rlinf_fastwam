from pathlib import Path
import json,time,os
L=Path(__file__).resolve().parent
D=L.parents[1]/'handoff182/poolplus186/full/x186'
read=lambda p:json.loads(p.read_bytes())
def capture():
    config=read(D/'prepared50.json')
    old=read(D/'extension-base/latest.json')
    run=D/'run'
    latest=read(run/'latest.json')
    boundary=old['step']
    status=dict(continuation=boundary,latest=latest['step'],planned=config['steps'],batch=config['batch'],
        windows=config['windows'],extended_draws=config['draws'],prefix_draws=old['draws'])
    assert boundary==read(D/'curve50.json')['at']==10500
    info=read(L/'installation.json')
    panel=json.loads((L/'panel50.log').read_text().strip().splitlines()[-1])
    assert all(k['after']==panel['generated_sha256'][f]for f,k in info.items())
    audit=json.loads((L/'audit50.log').read_text().strip().splitlines()[-1])
    assert audit['passed'] and audit['updated']==config['draws']
    est=read(L/'projection.json')
    tags=['step','lr','seconds','elapsed','loss','action','global_batch','added_through']
    records=[json.loads(k) for k in (run/'train.jsonl').read_text().splitlines() if k.endswith('}')]
    sample=[{k:r[k] for k in tags}for r in records if r['step'] in (boundary,boundary+1,boundary+25,boundary+250)]
    if latest['step']>boundary:
        assert latest['draws']==config['draws'] and latest['step']>=boundary+250
        for kind in ('step','optimizer'):
            path=run/f"{kind}-{latest['step']:06d}.pt"
            assert path.stat().st_size==latest[kind+'_bytes']
    return dict(status=status,progress=sample,checks=audit,schedule=panel,estimate=est,
        fields5=read(D/'isolated-fields/10500-test/summary.json'),
        style5=read(D/'style-first/10500/done.json'))
if __name__=='__main__':print(json.dumps(capture()))
