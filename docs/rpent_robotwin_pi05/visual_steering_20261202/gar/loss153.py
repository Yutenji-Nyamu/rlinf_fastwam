"""Extract GAR's exact checkpoint history and the displayed per-step progress series."""
from pathlib import Path
import re,json,statistics as stats,sys
from collections import Counter
from live152 import export
def analyze(job):
    launch=max((job/'launches').glob('*'))
    receipt=json.loads((launch/'outcome.json').read_bytes())
    checkpoints=json.loads((job/'checkpoint-loss-history.json').read_bytes())
    s=(launch/'driver.log').read_bytes().decode(errors='ignore')
    expr=r'(\d+)/50000 \[([\d:]+)<[^]\r\n]+time/step=([.\deE+-]+), time/training=([.\deE+-]+), train/grad_norm=([.\deE+-]+), train/learning_rate=([.\deE+-]+), train/loss=([.\deE+-]+)'
    rows={}
    for i,t,*arr in re.findall(expr,s):
        rows[int(i)]=[sum(int(v)*60**j for j,v in enumerate(t.split(':')[::-1])),*map(float,arr)]
    steps=sorted(rows)
    print('rows',len(steps),steps[:4],steps[-4:],flush=True)
    out=dict(elapsed=receipt['duration_seconds'],start=receipt['started'],end=receipt['finished'],count=len(steps),checkpoints=checkpoints,live=export(job),
        retain=json.loads((job/'retention118.json').read_bytes()),blocks=[],timing={},tails=[])
    assert len(checkpoints)==100 and receipt['exit_code']==0
    if steps:
        for i in range(500,50001,500):
            group=[rows[k]for k in range(i-499,i+1)if k in rows]
            if not group:continue
            out['blocks'].append([i,len(group),stats.mean(x[-1]for x in group),stats.median(x[1]for x in group),group[-1][1],group[-1][0]])
        for name,group in [('ordinary',[rows[k]for k in steps if k%500 and k>10]),('save',[rows[k]for k in steps if not k%500])]:
            out['timing'][name]=dict(n=len(group),median=stats.median(x[1]for x in group),p90=stats.quantiles([x[1]for x in group],n=10)[8],training=stats.median(x[2]for x in group),seconds=sum(x[1]for x in group))
    out['best']=sorted(checkpoints,key=checkpoints.get)[:6]
    for size in (500,1000,2500,5000,10000):
        avg=lambda k:stats.mean(checkpoints[str(i)] for i in range(50000-(k+1)*size+500,50001-k*size,500))
        out['tails'].append([size,avg(1),avg(0),100*(avg(0)/avg(1)-1)])
    print(out['timing'],out['tails'],flush=True)
    return out
if __name__=='__main__':
    job=Path(sys.argv[1])
    result=analyze(job)
    Path(__file__).with_name('loss153.json').write_text(json.dumps(result,indent=1))
