"""Always use the same fixed 48 scenarios. Split first-plan style from matched physical results."""
import statistics as stats, json, sys
from pathlib import Path
def read(path):return json.loads(path.read_bytes())
def summarize(panel,folder):
    assert len(panel)==len({(i['t'],i['seed']) for i in panel})==48
    first={(v['task'],v['seed']):v for v in read(folder/'style-first/50000/rows.json')}
    assert len(first)==240
    full=folder/'eval/step-050000/scores'
    out={}
    for idx,field,sign in [(1,'close',-1),(2,'approach_mm',-1),(3,'lift_mm',1)]:
        deltas=[]
        matched=[]
        for case in panel:
            t=case['t'];s=case['seed']
            y=first[t,s]['styles']
            for a,b in zip(y[0],y[idx]):
                if a and b and a[field] is not None and b[field] is not None:
                    deltas.append(b[field]-a[field])
            base=full/'reactive'/str(t)
            a,b=[base/str(ch)/str(s)/'result.json'for ch in (5,5+idx)]
            if not b.is_file():continue
            av,bv=read(a),read(b)
            assert av['seed']==bv['seed']==s and av['checkpoint']==bv['checkpoint'] and av['task']==bv['task']==case['task']
            assert av['complete']and bv['complete'] and av['settle']==bv['settle']==200 and av['channel']==5 and bv['channel']==5+idx
            matched.append(dict(t=t,seed=s,base=av['success'],other=bv['success'],stable=bv['success']and bv['stable'],delta=bv['steps']-av['steps']))
        same=[v['delta']for v in matched if v['base'] and v['other']]
        out[field]=dict(first_hands=len(deltas),intended=sum(i*sign>0 for i in deltas),median=stats.median(deltas) if deltas else None,
            live=dict(n=len(matched),base=sum(v['base']for v in matched),other=sum(v['other']for v in matched),stable=sum(v['stable']for v in matched),
                gain=sum(not v['base']and v['other']for v in matched),loss=sum(v['base']and not v['other']for v in matched),
                both=len(same),median_steps=stats.median(same) if same else None,by_task=[sum(v['t']==i for v in matched)for i in range(5)]))
    return out
if __name__=='__main__':print(json.dumps(summarize(read(Path(__file__).with_name('style48.json')),Path(sys.argv[1])),allow_nan=False))