"""Paired head-only resampling and exact Twin tile test, using completed JSON shards."""
import json
from pathlib import Path
import statistics
import sys


def read(f):
    return json.loads(f.read_bytes())


def summary(x):
    return dict(mean=round(statistics.mean(x),6),median=round(statistics.median(x),6),
        p95=round(statistics.quantiles(x,n=100,method='inclusive')[94],6),
        maximum=max(x),over10=sum(v>10 for v in x))


def build(d,partial=False):
    pairs=[r for f in sorted(d.glob('row-*.json')) for r in read(f) if 'restored'in r]
    records=read(d/'tile-audit.json')
    assert len(records)==len(set((r['seed'],r['step'])for r in records))==74
    assert len(pairs)==len(set((r['run'],r['layout'],r['step'])for r in pairs))
    if not partial:
        assert len(pairs)==180 and len(set(r['layout']for r in pairs))==8
    dojo={'n':len(pairs)}
    for k in ('direct','restored'):
        dojo[k]=summary([r[k] for r in pairs])
        dojo[k]['input_rgb_mae']=round(statistics.mean(127.5*r[k+'_input']for r in pairs),4)
        dojo[k]['grip_max']=max(r[k+'_grip']for r in pairs)
    dojo['direct_better']=sum(r['direct']<r['restored']for r in pairs)
    dojo['direct_input_better']=sum(r['direct_input']<r['restored_input']for r in pairs)
    dojo['layouts']={i:{k:round(statistics.mean(r[k]for r in pairs if r['layout']==i),5)for k in ('direct','restored')}
        for i in sorted(set(r['layout'] for r in pairs))}
    twin={'n':len(records),'tiles_per_camera':300*len(records),
        'unchanged16':[sum(r['exact_tiles'][i] for r in records)for i in range(3)],
        'head_unchanged8':sum(r['upper_8']for r in records)}
    for k in ('geometry','lighting','margin'):
        value={key:sum(r[k][key]for r in records)for key in ('reused','changed_tiles','modified_model_pixels')}
        value['model_changed_frames']=sum(r[k]['modified_model_pixels']>0 for r in records)
        value['max_error']=max(r[k]['max_error']for r in records)
        for key in ('raw_above','model_above'):
            value[key]={t:sum(r[k][key][t]for r in records)for t in records[0][k][key]}
        twin[k]=value
    return dict(dojo=dojo,twin=twin,dojo_frames=pairs,twin_frames=records)


if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1]),'partial'in sys.argv)))
