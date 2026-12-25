"""Summarize the fixed-noise probe without counting a proposal as an episode."""
import json,statistics,sys
from pathlib import Path
def summarize(r):
    out={}
    assert len({i['name']for i in r})==93
    for st in ['grasp','handle','carry','place','retreat']:
        by={}
        for method in ['0','1','1.25','1.5','2','local4','local8']:
            subset=[i for i in r if i['stage']==st and i['method']==method]
            assert subset and all((i['check']or 0)==0 for i in subset)
            ids={i['name']for i in subset}
            b=[i for i in r if i['name']in ids and i['method']=='1']
            assert len(b)==len(subset)==len(ids)
            metrics={k:round(statistics.median(i[k]for i in subset),6)for k in ('gain','outside','err','path_err')}
            metrics['n']=len(b)
            metrics['improved']=sum(e['err']<o['err'] for e,o in zip(subset,b))
            metrics['baseline_gain']=round(statistics.median(i['gain']for i in b),6)
            by[method]=metrics
        out[st]=by
    return out
if __name__=='__main__':
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_bytes()))))
