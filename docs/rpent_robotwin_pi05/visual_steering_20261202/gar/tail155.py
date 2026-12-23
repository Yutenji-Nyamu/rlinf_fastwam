"""Replay scene-level work at constant measured durations. No GPU or policy calls."""
import heapq
from switch155 import S,M,read,write,Path
def trials(step):
    cfg=read(S/f'runtime-global_step_{step}/plan.json')
    card={s:i%2 for i,l in enumerate(cfg['lanes'])for s, in l}
    assert len(card)==192
    table={}
    for e in cfg['entries']:
        times={}
        for f in Path(e['out']).glob('seed-*/group141.json'):
            row=read(f)
            times[int(f.parent.name[5:])]=(row['build']+row['run'],row['run'])
        if len(times)!=192:return None
        table[e['budget']]=times
    return cfg,card,table

def analyze(step,baseline):
    cfg,card,cost=trials(step)
    actual={s:sum(vals[s][0]for vals in cost.values())for s in card}
    prior=trials(baseline)[2]
    estimate={s:sum(4+max(15,min(400,prior[k][s][1])) for k in cost if k in prior)for s in card}
    order=sorted(card,key=lambda s:(-estimate[s],s))
    def plan(width):
        lanes=[[] for _ in range(width)]
        weights=[0.]*width
        for s in order:
            i=min((j for j in range(card[s],width,2)if len(lanes[j])<192//width),key=lambda j:(weights[j],len(lanes[j]),j))
            lanes[i].append(s);weights[i]+=estimate[s]
        return lanes
    def rec(lanes):
        t=[sum(actual[s] for s in l)for l in lanes]
        assert set(s for l in lanes for s in l)==set(card) and sum(map(len,lanes))==192
        assert all(all(card[s]==j%2 for s in l) for j,l in enumerate(lanes))
        return dict(busiest=round(max(t),1),idle_fraction=round(1-sum(t)/(len(lanes)*max(t)),4),
                    counts=[min(map(len,lanes)),max(map(len,lanes))])
    out=dict(weight=step,prior=baseline,groups=len(cost),measured=rec([[s for s, in l] for l in cfg['lanes']]))
    for n in [16,24]:
        fixed=plan(n)
        jobs=[[]for _ in range(n)];work=[0.]*n
        for s in order:
            i=min(range(card[s],n,2),key=lambda j:work[j])
            jobs[i].append(s)
            work[i]+=actual[s]
        out[str(n)]=dict(static=rec(fixed),pending=rec(jobs))
        left=[list(l)for l in fixed]
        active=[[]for _ in fixed];cpu=[0.]*n
        def pop(worker):
            ready=[j for j in range(worker%2,n,2) if left[j]]
            if not ready:return False
            owner=worker if left[worker]else max(ready,key=lambda j:len(left[j]))
            s=left[owner].pop(0)
            active[worker].append(s);cpu[worker]+=actual[s]
            return True
        heap=[(0,i)for i in range(n)]
        while heap:
            _,i=heapq.heappop(heap)
            if pop(i):heapq.heappush(heap,(cpu[i],i))
        out[str(n)]['transfer']=rec(active)
    return out
if __name__=='__main__':
    rows=[analyze(44000,50000),analyze(50000,44000)]
    if trials(45000):rows.append(analyze(45000,44000))
    write(M/'balance155.json',dict(rows=rows))
    print(rows,flush=True)
