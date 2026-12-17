"""Collect matched native, synthetic and half-resolution CPU policy responses. No GPU runs."""
import json,statistics,sys
from pathlib import Path

def load(path):
    return json.loads(path.read_bytes())

def read_twin(folder,pattern):
    return {(r['seed'],r['step']):r for f in sorted(folder.glob(pattern))for r in load(f)}

def merge(root,strict=True):
    folder=root/'rt94'
    primary=read_twin(folder,'pair-*.json')
    second=read_twin(folder,'hybrid-*.json')
    if strict:
        assert len(primary)==74 and primary.keys()==second.keys()
    twin=[]
    for key in sorted(primary):
        row=primary[key]
        extra=second.get(key,{})
        if extra:
            assert abs(row['control']['degrees']-extra['control']['degrees'])<1e-4
        item=dict(seed=key[0],step=key[1])
        for tag in ('full','head','wrists','low','mixed'):
            rec=extra if tag in ('low','mixed')else row
            if strict:assert tag in rec
            if tag in rec:
                item[tag]=round(rec[tag]['degrees'],6)
                item[tag+'_grip']=round(rec[tag]['grip'],6)
        twin.append(item)
    older={}
    for path in sorted((root/'b8_79').glob('row-*.json')):
        rec=load(path)
        for index in rec['active']:
            key=rec['source'],rec['step'],index
            assert key not in older
            older[key]=rec
    dojo=[]
    for i in range(3):
        rows=[r for f in sorted((root/f'rt94dojo{i}').glob('part-*.json')) for r in load(f)]
        if strict:assert len(rows)==[64,64,56][i]
        limit=[64,64,52][i]
        if len(rows)>limit:
            for r in rows[limit:]:
                assert all(r[k]==rows[limit-1][k]for k in ('source','layout','step','row'))
        for r in rows[:limit]:
            item=dict(run=r['source'],layout=r['layout'],step=r['step'])
            for k in ('full','low','mixed'):
                item[k]=round(r[k]['rms'],6)
                item[k+'_grip']=round(r[k]['grip'],6)
            key='accel65/'+r['source'],r['step'],r['row']
            if key in older:
                prev=older[key]
                idx=r['row']
                assert prev['ids'][idx]==r['layout']
                for name,new in [('direct','triple_direct'),('resized','triple_restored')]:
                    for metric,t in [('rms',''),('grip','_grip')]:
                        item[new+t]=round(prev[name][metric][idx],6)
                item['native_check']=round(abs(prev['cpu_gpu']['rms'][idx]-r['native_cpu_gpu']['rms']),6)
            dojo.append(item)
    assert len(set((r['run'],r['layout'],r['step'])for r in dojo))==len(dojo)
    if strict:
        assert len(twin)==74 and len(set(r['seed']for r in twin))==13
        assert len(dojo)==180 and len(set(r['layout']for r in dojo))==8
    areas={}
    for c,e in load(folder/'areas.json').items():
        n=sum(x[0] for x in e.values())
        err=sum(x[1]for x in e.values())
        areas[c]={k:dict(pixels_pct=round(v/n*100,2),error_pct=round(w/err*100,2),mae=round(w/(3*v),2) if v else None)for k,(v,w)in e.items()}
    return dict(twin=stats(twin,['full','head','wrists','low','mixed'],'seed'),
                dojo=stats(dojo,['full','low','mixed','triple_direct','triple_restored'],'layout'),areas=areas,
                twin_frames=twin,dojo_frames=dojo)

def stats(rows,keys,unit):
    results={}
    for k in keys:
        v=[r[k]for r in rows if k in r]
        if not v:continue
        results[k]=dict(n=len(v),mean=round(statistics.mean(v),4),median=round(statistics.median(v),4),
                        p95=round(statistics.quantiles(v,n=100,method='inclusive')[94],4),
                        maximum=max(v),over10=sum(x>10 for x in v))
    paired=[r for r in rows if 'low'in r and 'mixed'in r]
    if paired:
        groups=sorted(set(r[unit] for r in paired))
        results['hybrid_vs_low']=dict(improved=sum(r['mixed']<r['low']for r in paired),
            by_group={g:round(statistics.mean(r['mixed']-r['low']for r in paired if r[unit]==g),4) for g in groups},
            corrected=sum(r['mixed']<=10<r['low']for r in paired),
            regressed=sum(r['low']<=10<r['mixed']for r in paired))
    return results

if __name__=='__main__':
    print(json.dumps(merge(Path(sys.argv[1]),'partial'not in sys.argv)))
