"""Summarize real steps, not rank-seconds. Keep cold steps and checkpoint overhead distinct."""
from pathlib import Path
import re,json,statistics as s,ast,time,hashlib
H=Path(__file__).resolve().parent
G=H.parent
def read(f):return json.loads(f.read_bytes())
jobs=Path(read(G/'finished.json')['raw']).parents[2]
progress=re.compile(rb'\|\s*(\d+)/50000 \[(\d+):(\d+)(?::(\d+))?<.{0,105}?time/step=([.0-9e+-]+), time/training=([.0-9e+-]+)')
def stat(a):
    a=sorted(a)
    if not a:return {}
    p95=s.quantiles(a,n=20,method='inclusive')[-1] if len(a)>1 else a[0]
    return dict(n=len(a),mean=round(s.mean(a),6),p50=round(s.median(a),6),p95=round(p95,6),seconds=round(sum(a),3))
def measure(job):
    data={};ck={};last_ranges=[]
    for f in sorted(job.glob('launches/*/driver.log')):
        d=f.read_bytes()
        records={}
        for match in progress.finditer(d):
            k,h,m,sec,wall,train=match.groups()
            elapsed=int(h)*3600+int(m)*60+int(sec)if sec else int(h)*60+int(m)
            records[int(k)]=[float(wall),float(train),elapsed]
        if not records:continue
        data.update(records)
        last_ranges.append([min(records),max(records),max(r[2]for r in records.values())])
        for match in re.finditer(rb"gar_checkpoint_timing\s*(\{'step': [^}\r\n]+\})",d):
            c=ast.literal_eval(match[1].decode())
            ck[c['step'],c['rank']]=c
    if not data:return dict(n=0)
    rows=[(i,*data[i][:2])for i in sorted(data)]
    n=max(data)
    regular=[t for i,t,c in rows if i%500]
    stages={}
    for a,b in [(1,500),(501,1000),(1001,1500),(1501,2500),(2501,50000),(max(n-499,1),n)]:
        if a>n:continue
        stages[str(a)+'-'+str(min(b,n))]=stat([t for i,t,c in rows if a<=i<=b and i%500])
    timing={}
    for rank in (0,1):
        d=[x for (i,r),x in ck.items() if r==rank]
        timing[str(rank)]={k:stat([x[k]for x in d]) for k in ('prepare','fsdp','pack_write','release_sync','publish_sync')}
    stats=[]
    for rank in (0,1):
        f=job/f'prefix125-rank-{rank}.json'
        if f.exists():
            c=read(f)
            stats.append({k:c.get(k) for k in ('warm_batches','batches','conflicts','recent_hits','recent_batches','peer_misses','h2d_bytes','allocated_bytes')})
    # Compare the first few updates after a verified save with the preceding five.
    post={};excess=[]
    for k,_ in sorted(ck):
        if k in post or not all(t in data for t in range(k-5,k+4)):continue
        before=s.median([data[i][0] for i in range(k-5,k)])
        after=[data[i][0] for i in range(k+1,k+4)]
        post[k]=after
        excess.append(sum(after)-3*before)
    return dict(job=job.name,n=len(data),last=n,launches=last_ranges,normal=stat(regular),interval=stages,
                post_save_three_steps=post if n<10000 else list(post.items())[:5],post_vs_previous=stat(excess),
                step=stat([t for i,t,c in rows]),training=stat([c for i,t,c in rows]),
                checkpoint_overhead=stat([t-c for i,t,c in rows if not i%500]),
                residual=stat([t-c for i,t,c in rows if i%500]),saves=timing,prefix=stats)
def evaluation(base):
    v=read(base/'runtime-48000/verified.json')
    rows=[]
    for entry in v['reports']:
        cases=entry['cases']
        per_lane=[sum(z['build']+z['run']for z in cases if z['lane']==i)for i in range(8)]
        rows.append(dict(channel=entry['budget'],build=stat([z['build']for z in cases]),run=stat([z['run']for z in cases]),
                    lane=stat(per_lane),reused=sum(z['reuse']for z in cases),requests=entry['requests'],hits=entry['hits']))
    return dict(load=v['load_s'],runtime=v['rollout_s'],total=v['total_s'],rows=rows)
def main():
    report={x:measure(jobs/x)for x in ['gar117-raw','gar117-guided','gar143-one','gar149a-one']}
    for k,r in report.items():
        print(k,r['n'],r.get('launches'),r.get('checkpoint_overhead'),flush=True)
    for e in ['one-selection143','one-selection149front']:report[e]=evaluation(G/e)
    (H/'speed150.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':main()
