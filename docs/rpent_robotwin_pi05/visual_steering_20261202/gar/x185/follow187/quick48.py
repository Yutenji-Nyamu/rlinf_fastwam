"""CPU test of a checkpoint on only the 96 A/B endpoint inputs. Independent of the formal 778 run."""
from daily48 import folder,h
from exposure import D,FK,read,cases,sparse,Image
from evalfollow import decode,metrics
from xmodel import Engine,features
from pathlib import Path
import os,time,json,sys
import torch,numpy as np

@torch.inference_mode()
def main():
    assert not torch.cuda.is_available() and not os.environ.get('CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(6);torch.set_num_interop_threads(1)
    base=read(folder/'daily48.json')
    sel={r['name']:r for r in base['selected']}
    assert len(sel)==48 and h('|'.join(sel))==base['digest']
    tick=time.monotonic()
    checkpoint=Path(sys.argv[1]) if len(sys.argv)>1 else D/'run/step-050000.pt'
    out=Path(sys.argv[2]) if len(sys.argv)>2 else folder/'daily48_check.json'
    assert not out.exists(), 'supply a fresh result path'
    engine=Engine(D/'base',checkpoint,'cpu')
    fk=FK()
    noise=torch.randn(1,160,20,generator=torch.Generator().manual_seed(143)).numpy()
    rows=[]
    start=time.monotonic()
    for ref,j,arm,rgb,state,paths in cases('joint'):
        name=ref['name']
        if name not in sel:continue
        assert all(ref[k]==sel[name][k] for k in ('col','stage','slot','clock','seed'))
        g,bits=map(np.stack,zip(*(sparse(fk,[dict(slot=j+1,offset=arm.start,values=paths[k][j,arm])])for k in [0,1])))
        b=engine.proc([Image.fromarray(v)for v in rgb],ref['text'])
        ctx=features(engine.base,b['input_ids'],b['image_input'])
        raw=engine.from_features(tuple(x.expand(2,-1,-1)for x in ctx),np.repeat(fk.ee(state).reshape(1,16),2,0),
                                 np.repeat(noise,2,0),g,bits)
        assert raw.shape==(2,160,20)and np.isfinite(raw).all()
        pred=decode(raw).reshape(2,160,16)
        probe=metrics(ref,j,{k:fk.ee(v)for k,v in paths.items()},dict(enumerate(pred)))['hand']
        v=dict(name=name,stage=ref['stage'])
        for unit in ('mm','deg'):
            v[unit]=dict(gap=probe[unit]['target_gap'],x=probe[unit]['target_gain'])
        rows.append(v)
        if len(rows)%12==0: print('group',len(rows),time.monotonic()-tick,flush=True)
    assert len(rows)==48
    doc=dict(digest=base['digest'],checkpoint=checkpoint.name,groups=48,outputs=96,rows=rows,
             init_seconds=start-tick,inference_seconds=time.monotonic()-start)
    if len(sys.argv)==1:
        old=read(folder/'daily48_results.json')
        assert old['selection_digest']==base['digest']
        previous={r['name']:r for r in old['rows']}
        gaps={}
        for unit,threshold in [('mm',10),('deg',5)]:
            actual=[r for r in rows if r[unit]['gap']>=threshold]
            errors=[abs(r[unit]['x']-previous[r['name']][unit]['x'])for r in actual]
            gaps[unit]=dict(max_gain_difference=max(errors),
                            decisions_changed=sum((r[unit]['x']>=.5)!=(previous[r['name']][unit]['x']>=.5)for r in actual))
        doc['vs_full']=gaps
    def stats(unit,threshold,group):
        valid=[r for r in group if r[unit]['gap']>=threshold]
        return dict(n=len(valid),over_half=sum(r[unit]['x']>=.5 for r in valid))
    doc['counts']={label:stats('mm',10,[r for r in rows if ('order'in r['stage'])==condition])
                   for label,condition in [('order',True),('local',False)]}
    doc['counts']['rotation']=stats('deg',5,rows)
    out.write_text(json.dumps(doc,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n',encoding='utf8')
    print('done',doc.get('vs_full'),doc['counts'],time.monotonic()-tick)
if __name__=='__main__':main()
