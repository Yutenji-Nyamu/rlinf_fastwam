from pathlib import Path
import json,statistics,sys
def scores(p):
    read=lambda f:json.loads(f.read_bytes())
    result={}
    origin=None
    for step in [10500,30000,48500,50000]:
        folder=(p/'follow-progress'/str(step))if step!=50000 else p/'eval/step-050000/follow'
        r=read(folder/'report.json')
        done=read(folder/'done.json')
        assert r['revision']==done['revision'] and len(r['rows'])==778 and done['outputs']==3215
        a={row['name']:row for row in r['rows']}
        if not origin:origin=a
        assert len(a)==778 and origin.keys()==a.keys()
        buckets={}
        for k,threshold in [('mm',10),('deg',5)]:
            items=[v for v in a.values()if v['hand'][k]['target_gap']>=threshold]
            def tab(rows):
                vals=[v['hand'][k] for v in rows]
                return dict(n=len(vals),pass_half=sum(v['target_gain']>=.5 for v in vals),
                            median_gain=statistics.median(v['target_gain']for v in vals),
                            median_error=statistics.median(v['mean_error']for v in vals))
            assert all(abs(v['hand'][k]['target_gap']-origin[v['name']]['hand'][k]['target_gap'])<1e-5 for v in items)
            buckets[k]=dict(all=tab(items),can_scan_order=tab([v for v in items if 'order'in v['name']]),
                            drawer_order=tab([v for v in items if v['name'].startswith('macro-')]),
                            local=tab([v for v in items if 'order'not in v['name'] and not v['name'].startswith('macro-')]))
        result[str(step)]=dict(revision=r['revision'],n=len(a),outputs=done['outputs'],**buckets)
    return result
if __name__=='__main__':print(json.dumps(scores(Path(sys.argv[1]))))
