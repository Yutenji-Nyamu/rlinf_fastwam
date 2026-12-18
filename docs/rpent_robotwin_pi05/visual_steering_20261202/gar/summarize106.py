"""Regenerate the local trial ledger. Does not read or publish images or model weights."""
from pathlib import Path
import json, sys
import numpy as np

def summary(p):
    ledger={}
    def read(k):
        return json.loads((p/f'g106_{k}.json').read_bytes())
    def pack(x):
        if x.get('won') is None:
            return {k:x[k] for k in ('rule','start','prefix_error','won','error') if k in x}
        a=np.array(x['track'])
        t=x.get('revise')
        tip=a[-1,:3]-a[-1,3:6]
        assert x['prefix_error']==0
        return dict(start=x['start'],steps=len(a),won=x['won'],open=x['release'],revise=t,
              final_cm=np.round(100*tip,2).tolist(),rule=x.get('rule'),
              at_revision=sorted(set(r[2]for r in x.get('hits',[])if r[0]==t-1 and ('fl_link' in r[2] or r[2]=='left_camera')))if t else [])
    original=read('physical')
    for name in ('physical','edge','feedback','delayed'):
        for key,v in read(name).items():
            seed,start,method=key.split('-')
            assert v['start']==int(start)
            row=ledger.setdefault(seed,{})
            if method=='via' and name!='physical':
                assert original[key]['track']==v['track'][:50]
                method='via_100'
            if method in ('feedback','delayed'):
                prv=original[seed+'-'+start+'-via']['track']
                compare=(v['revise']-1)if v['revise']else len(prv)
                assert prv[:compare]==v['track'][:compare]
            row[method]=pack(v)
    extra={s:pack(v) for s,v in read('others').items()}
    clock=read('clock')
    delayed={k.split('-')[0]:v for k,v in read('delayed').items() if k.endswith('-delayed')}
    delayed.update(read('others'))
    assert len(clock)==len(delayed)==10
    for seed,item in clock.items():
        ref=delayed[seed]
        assert item['start']==ref['start'] and item['rule'] in ('place','release')
        n=min(item['release'],ref.get('revise') or 100,ref['release'])-1
        delta=np.max(np.abs(np.array(item['track'][:n])-ref['track'][:n])) if n else 0
        item['common_error']=float(delta)
    return dict(initial=ledger,additional=extra,clock={s:dict(pack(v),common_error=v['common_error']) for s,v in clock.items()})
if __name__=='__main__':
    meta=summary(Path(sys.argv[1]))
    Path(__file__).with_name('tools106.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    for s,t in meta['initial'].items():
        print(s,[(k,x['won'],x['steps'],x.get('revise'))for k,x in t.items()])
    print(meta['additional'])
