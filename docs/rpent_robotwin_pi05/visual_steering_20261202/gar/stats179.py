"""Report the three four-style comparisons and actual (not configured) runtime paths."""
from pathlib import Path
from collections import Counter
import os,json,numpy as np,re
M=Path(__file__).resolve().parent
G=M.parent
W=G/'handoff174'
H=W/'style-selection159'
Z=M/'round179'
def read(path):return json.loads(path.read_bytes())
def med(a):
    a=[x for x in a if x is not None and np.isfinite(x)]
    return round(float(np.median(a)),3) if a else None
def compare(folder):
    table=read(folder/'measured152.json')['episodes']
    n=table['5']
    summary={}
    for k,style in zip('5678',['normal','fast','careful','lift_high']):
        s=table[k]
        assert len(s)==192 and s.keys()==n.keys()
        good=[i for i in s if s[i]['ok']]
        pair=[i for i in good if n[i]['ok']]
        delta={f:[s[i][f]-n[i][f] for i in pair if s[i][f]!=None and n[i][f]!=None] for f in ('steps','pick_near','handle_near','sustained_mm','calls','approach_steps')}
        summary[style]=dict(success=len(good),steps=med([s[i]['steps']for i in good]),common=len(pair),
            gained=len(good)-len(pair),lost=sum(v['ok']for v in n.values())-len(pair),
            delta={f:med(d) for f,d in delta.items()},faster=sum(d<0 for d in delta['steps']),
            slower=sum(d>0 for d in delta['steps']),higher=sum(d>0 for d in delta['sustained_mm']),
            calls=sum(t['calls']for t in s.values()),failed=sorted(int(i)for i in s if i not in good))
    return summary
def runtime():
    counters=Counter()
    times={};width=Counter();hours=[]
    for f in sorted(H.glob('runtime*/verified.json')):
        v=read(f);cases=[c for row in v['reports'] for c in row['cases']]
        counters['reuse']+=sum(int(i['reuse'])for i in cases)
        times[f.parent.name]=[v['load_s'],v['rollout_s'],v['total_s'],len(cases),len(set(i['lane']for i in cases))]
    for f in sorted((H/'rollouts').glob('*/formal/A/batches-g*.jsonl')):
        for r in map(json.loads,f.read_text().splitlines()):
            a=r['requests'][0]['gar_audit']
            key=(r['time'],r['batch_id'])
            hours.append(key)
            width[(a['network_rows'],a['shadow4'],a.get('width_match'))]+=1
            counters['requests']+=len(r['requests'])
    telemetry=[]
    for name in ['telemetry','extra175_telemetry']:
        rows=list(map(json.loads,(W/(name+'.jsonl')).read_text().splitlines()))
        t=read_history()
        if name=='telemetry':rows=[r for r in rows if r[0]>=t['gar174_eval']]
        telemetry+=rows
    return dict(times=times,counts=counters,width={str(k):v for k,v in width.items()},rows=len(hours),unique=len(set(hours)),
        median_gib=[med([r[i][0]/1024 for r in telemetry]) for i in (2,3)],peak_gib=[max(r[i][0]for r in telemetry)/1024 for i in (2,3)],
        available_min_gib=min(r[1]for r in telemetry)/1024)
def read_history():
    return {r['stage']:r['time']for r in map(json.loads,(W/'history.jsonl').read_text().splitlines())}
def training(job):
    records={}
    pattern=rb'(\d+)/(?:33500|66500|100000) \[[^\r\n]*?time/step=([\d.e+-]+)[^\r\n]+?train/loss=([\d.e+-]+)'
    for f in sorted(job.glob('launches/*/driver.log')):
        for t,seconds,loss in re.findall(pattern,f.read_bytes()):
            records[int(t)]=[float(seconds),float(loss)]
    return dict(samples=len(records),seconds_median=med([v[0]for v in records.values()]),tail={
        str(k):round(float(np.mean([v[1] for i,v in records.items()if k-5000<i<=k])),9)
        for k in range(5000,100001,5000) if any(k-5000<i<=k for i in records)})
if __name__=='__main__':
    import sys
    os.nice(15)
    scores={str(i):compare(H/(('runtime' if i==84500 else 'runtime175')+'-global_step_'+str(i)))for i in (84500,90000,100000)}
    p=G/'handoff170/style-selection159/runtime-global_step_100000'
    if p.is_dir():scores['prior100k']=compare(p)
    results=dict(scores=scores,runtime=runtime(),training=training(Path(sys.argv[1])))
    for f in W.glob('gar174-one-global*follow.json'):
        z=read(f)
        results[f.stem]={'summary':z['summary'],'example':next(i for i in z['rows']if i['name']=='340-carry-far')}
    results['cfg']=read(W/'cfg175.json')['summary']
    (Z/'stats179.json').write_text(json.dumps(results,allow_nan=False))
    print('saved')
