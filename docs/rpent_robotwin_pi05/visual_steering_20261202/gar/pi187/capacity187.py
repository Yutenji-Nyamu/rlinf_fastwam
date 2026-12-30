"""Trace replay. No new model calls. Service times held constant while worker counts change."""
from lanes187 import *
import heapq
def breakdown(label):
    d=U/label
    report=w.read(d/'status.json')
    spans=[]
    for r in report['completed']:
        item=d/r['key'];protocol=item/'protocol187.json';first=item/'frame-000.json'
        if not first.exists():continue
        begin=first.stat().st_mtime-r['boot']
        start=protocol.stat().st_mtime
        delay=w.read(item/'result.json')['history'][0]['latency']
        spans.append([r.get('order',0),start-begin,first.stat().st_mtime-start,delay,r['boot']])
    def group(rows):
        if not rows:return None
        return dict(n=len(rows),med=[round(float(i),3)for i in np.median(rows,axis=0)],first_min=round(min(i[-1]for i in rows),3))
    return dict(before_scene_scene_and_frame_first_network_included_total=group([s[1:]for s in spans if not s[0]]),
                resident_repeat=group([s[1:]for s in spans if s[0]]))
def predict(eps,n,cap,reset):
    # First scene has the measured fixed process startup. Remaining resets use the measured resident cost.
    now=0;events=[];free=[0.]*cap;wait=[];total=0
    def feed(i,start):
        if i>=len(eps):return
        heapq.heappush(events,(start+(10.99*n if i<n else reset),i,0))
    for i in range(n):feed(i,0)
    next_id=n
    while events:
        clock,i,j=heapq.heappop(events)
        ep=eps[i];ts=ep['history']
        if j==len(ts):
            now=clock
            feed(next_id,clock)
            next_id+=1;continue
        h=ts[j]
        begin=max(clock,heapq.heappop(free))
        wait.append(begin-clock)
        seconds=h['answer']['seconds']+1.14
        total+=seconds
        heapq.heappush(free,begin+seconds)
        residual=max(0.,ep['wall']-sum(a['wall']for a in ts))
        heapq.heappush(events,(begin+seconds+residual/len(ts)+h['latency'],i,j+1))
    return dict(sim=n,requests=cap,minutes=round(now/60,1),wait=round(stat.mean(wait),2),busy_percent=round(100*total/now/cap,2))
def run():
    refs,_=select()
    eps=[w.read(d/'result.json') for _,d in sorted(refs.items())]
    assert len(eps)==240 and sum(e['calls']for e in eps)==559
    eps.sort(key=lambda r:-r['steps'])
    cfg=[(10,8),(10,10),(12,8),(12,10),(16,8),(16,12),(20,12),(20,16),(24,16)]
    return dict(detail={lab:breakdown(lab)for lab in ('lanes24','lanes12','lanes10resident','bound8')},
            model_fixed=[predict(eps,n,cap,22.46)for n,cap in cfg],
            model_contended=[predict(eps,n,cap,22.46*n/10)for n,cap in cfg])
if __name__=='__main__':print(json.dumps(run()))
