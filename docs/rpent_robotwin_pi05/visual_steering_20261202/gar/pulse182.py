"""One read-only snapshot. Run by hand. No timers, connections, background service or GPU context."""
from pathlib import Path
import json,time,statistics
from budget182 import JOINT
A=Path(__file__).resolve().parent

def read(file):
    return json.loads(file.read_bytes())if file.is_file()else {}
def snapshot():
    from build182 import W,JOBS
    job=JOBS/'gar182-five'
    recipe=read(job/'recipe.json')
    if recipe:
        assert recipe['steps']==recipe['optimizer']['total_training_steps']==JOINT
    counts=read(job/'retention118.json')
    saved=counts.get('latest',0)
    measured={k:float(v) for k,v in read(job/'checkpoint-loss-history.json').items() if 0<int(k)<=saved}
    rows=[read(job/('train143-%d.json'%r)) for r in [0,1]]
    steps=max(saved,min(r.get('step',0)for r in rows))
    learning=read(W/'running.json')
    state=read(A/'foreground.json').get('name')
    if state=='learn_joint':state=learning.get('stage',state)
    if (A/'recorded.json').is_file():filmed=1909
    else:
        filmed=sum((A/'frames'/r['key']/'pass.json').is_file()for r in read(A/'study.json')['items'])
    t=[max(a,b) for a,b in zip(*(r.get('step_seconds',[])for r in rows))]
    rate=None if len(t)<4 else round(32/statistics.median(t[-90:]),2)
    actual=read(W/'joint/draws32.json')
    assert 0<=saved<=steps<=JOINT and actual.get('steps',JOINT)==JOINT
    stat=read(A/'coverage-starts-actual.json')
    return dict(stamp=time.strftime('%Y-%m-%d %H:%M',time.gmtime(time.time()+28800)),phase=state,filmed=filmed,
           pool=bool(actual),verified=bool(stat),steps=steps,saved=saved,budget=JOINT,
           ready=bool(recipe),loss=sorted([[int(k),round(v,9)]for k,v in measured.items()]),
           throughput=rate,updates=[r.get('cache',{}).get('warm_batches',0)for r in rows],
           batches=[r.get('cache',{}).get('batches',0) for r in rows],
           blocks=len(list((W/'joint').glob('completed*.json'))),
           schedule=sorted(set(counts.get('evaluation',[]))))
if __name__=='__main__':print(json.dumps(snapshot(),separators=(',',':')))
