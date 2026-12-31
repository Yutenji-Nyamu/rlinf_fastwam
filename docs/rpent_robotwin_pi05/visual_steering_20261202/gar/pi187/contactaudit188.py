"""One row per treatment scene. No observation or model internals are published."""
from pathlib import Path
import json,sys,collections
W=Path(__file__).resolve().parent
H=W.parents[1]/'handoff182'
V=H/'astra187/v2/serial187'
Y=V/'contact188-6-18'
read=lambda f:json.loads(f.read_bytes())
def row(k):
    d=Y/k
    old=read(V/'ten-mid-gar187-five-50000'/k/'result.json')
    r=read(d/'result.json')
    assert r['revision']==old['revision'] and r['settle']==0
    segments={}
    rev=[]
    for j,h in enumerate(r['history']):
        ans=h['answer']
        ct=len(h['commit']['goals'])
        sym='退' if ans.get('original')else '收' if ans['decision']=='accept' else str(ct)
        segments.setdefault(h['start'],[]).append(sym)
        rev.append(dict(v=h['version'],begin=h['start'],decision=sym,reason=ans['note'][:165],input=h['input']))
        assert h['version']<=6 and h['budget']['episode_call']==j+1<=18
    f=read(d/'focus.json')if (d/'focus.json').is_file()else None
    return dict(task=r['t'],seed=r['seed'],old=old['success'],new=r['success'],old_calls=old['calls'],calls=r['calls'],
                steps=r['steps'],before=old['steps'],segments=list(segments.values()),reasons=rev,probe=f)
def make():
    keys=read(Y/'keys.json')
    rows=[row(k)for k in keys if (Y/k/'result.json').is_file()]
    print(len(rows),sum(r['new']for r in rows),sum(r['calls']for r in rows))
    if len(rows)!=32:return
    from receipt187 import used
    receipts=used([read(Y/k/'result.json')for k in keys])
    prev=used([read(V/'ten-mid-gar187-five-50000'/k/'result.json')for k in keys])
    metrics=read(Y/'done.json')if (Y/'done.json').is_file()else {}
    data=dict(ckpt=50000,protocol='contact188-6-18',prior=prev,current=receipts,wall_s=metrics.get('seconds'),rows=rows)
    (W/'contact32.json').write_text(json.dumps(data,ensure_ascii=False))
if __name__=='__main__':
    sys.path.insert(0,str(W.parent/'work187'))
    make()
