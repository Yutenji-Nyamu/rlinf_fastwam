"""Compare the same 48 initial states, both styles and the same 24 workers. Cold start is kept in the totals."""
from collections import Counter,defaultdict
import json,time,statistics as st
from switch155 import M,G,W,S,write,read
def summary(d):
    cfg=read(d/'plan.json')
    doc=read(d/'verified.json')
    out={k:doc[k] for k in ('load_s','rollout_s','total_s')}
    ready=(d/'verified.json').stat().st_mtime-doc['total_s']+doc['load_s']
    files=[f for e in cfg['entries']for f in __import__('pathlib').Path(e['out']).glob('seed-*/group141.json')]
    assert len(files)==96
    assert all(read(f)['exact']for f in files)
    lanes=defaultdict(list);rows=[];why=Counter();moves=Counter()
    for f in files:
        r=read(f);c=0;duration=0
        for line in (f.parent/'reaction.jsonl').read_bytes().splitlines():
            v=json.loads(line);j=v['decision']
            if j.get('first',v['start'])==v['start']:
                duration+=j.get('cpu_s',0)
                why[j.get('reason',j.get('route','other'))]+=1
            c+=1
            for v2 in v['attempts']:moves[v2.get('mode','unknown')]+=1
        end=f.stat().st_mtime-ready
        x=dict(b=r['budget'],wave=r['wave'],lane=r['lane'],seed=r['seed'],calls=r['calls'],success=r['success'],
           end=end,begin=end-r['build']-r['run'],build=r['build'],run=r['run'],reactive=duration)
        lanes[x['lane']].append(x);rows.append(x)
    last=max(lanes.values(),key=lambda cells:max(t['end']for t in cells))
    def totals(cells):
        return {k:round(sum(r[k]for r in cells),2)for k in ('build','run','reactive')}
    def stats(cells):
        return dict(count=len(cells),**{k:round(st.median(r[k]for r in cells),2)for k in ('build','run','reactive','begin','end')})
    assert all(len({r['seed']for r in rows if r['b']==i})==48 for i in (5,6))and len(lanes)==24
    out.update(success=sum(r['success']for r in rows),calls=sum(r['calls']for r in rows),
               median_worker_start=round(st.median(min(v['begin']for v in values)for values in lanes.values()),2),
               last_lane=dict(lane=last[0]['lane'],scenes=sorted({r['seed']for r in last}),
                 begin=round(min(v['begin']for v in last),2),other=round(doc['rollout_s']-sum(v['build']+v['run']for v in last)-min(v['begin']for v in last),2),**totals(last)),
               per_lane=sorted(len(q)//2 for q in lanes.values()),worker_s=totals(rows),why=why,moves=moves,
               phase={str(w)+'-'+str(i):stats([r for r in rows if r['wave']==w and r['b']==i]) for w in sorted({t['wave']for t in rows})for i in (5,6)},
               times={str(i):stats([r for r in rows if r['b']==i])for i in (5,6)})
    return out,{(v['b'],v['seed']):v for v in rows}
def main():
    w=G/'handoff157'
    for _ in range(500):
        if (w/'resume.json').exists():break
        time.sleep(2)
    a,x=summary(S/'throughput155/w24')
    b,y=summary(S/'throughput157/w24')
    assert x.keys()==y.keys()
    paired={str(k):{j:round(st.median(y[i][j]-x[i][j]for i in x if i[0]==k),3)
        for j in ('build','run','reactive')}for k in (5,6)}
    result={'baseline':a,'current':b,'paired_delta':paired,'trial':read(w/'trial.json') if (w/'trial.json').is_file()else {},
        'before':read(W/'choice.json')['results']['24'],'entry_step':read(w/'saved.json')['step'],
        'switch_to_resume_s':round(read(w/'resume.json')['ts']-read(w/'saved.json')['ts'],2)}
    write(M/'timing157.json',result)
    print(result,flush=True)
if __name__=='__main__':main()
