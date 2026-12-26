"""Summarize committed client, model and GPU timing without mixing model requests with episodes."""
from pathlib import Path
from collections import Counter
import json,statistics,time,math,sys
A=Path(__file__).resolve().parent;W=A.parents[1]/'handoff182'
def read(p):return json.loads(p.read_bytes())
def median(x):
    values=list(x)
    return round(statistics.median(values),3)if values else None
def perf(folder,t):
    profile=read(folder/str(t)/'profile.json')
    rows=[read(p)for p in (folder/str(t)).glob('*/*/result.json')]
    samples=[]
    for f in folder.glob(f'clients-{t}-*/resources.jsonl'):
        samples.extend(json.loads(x)for x in f.read_text().splitlines()if x.strip())
    assert rows and samples and len(rows)==profile['total']
    assert all(not x['errors'] for x in rows)
    times={k:round(sum(x[k]for x in rows),2) for k in ('wall','policy_s','execution_s','preview_s','pixels_s','reset_s')}
    medians=[median(r['gpu'][i][1]/1024 for r in samples)for i in [0,1]]
    use=[median(r['gpu'][i][2]for r in samples)for i in [0,1]]
    wall=profile['wall']
    lanes=profile['lanes']
    ready=[x for x in samples if x['done']>0]
    finished=sorted(r["complete"]for r in rows)
    endgap=finished[-1]-finished[-2]if len(finished)>1 else 0.
    shape=Counter()
    for x in rows:
        for tick in x['events']:
            a=tick.get('audit')or {}
            shape[a.get('network_rows',0)]+=1
    return dict(task=rows[0]['task'],bank=rows[0]['scenes'],active_lanes=lanes,total=len(rows),wall=wall,
      successes=sum(x['success']for x in rows),episode_calls=sum(len(x['calls'])for x in rows),
      seconds_per_192=round(192*wall/len(rows),2),episodes_per_hour=round(3600*len(rows)/wall,2),
      gpu_median_gib=medians,gpu_peak_gib=[round(k/1024,2)for k in profile['peak_mib']],
      median_active_percent=use,host_available_min_gib=profile['min_host'],slots_busy=round(times['wall']/wall/lanes,4),
      elapsed_first_receipt=ready[0]['elapsed']if ready else None,native_action_steps=sum(r['steps']for r in rows),
      last_episode_gap_s=round(endgap,2),requests_by_rows=dict(shape),client_seconds=times,
      conditional_width_checks=sum(e['compares']for e in profile['conditions']),differences=sum(e['unequal']for e in profile['conditions']),
      process_retries=profile['affected'])
def count_width(folder):
 by=Counter();bad=[];same=0
 for f in folder.rglob('net?-channel*.jsonl'):
  for line in f.read_text().splitlines():
   if not line.strip():continue
   ev=json.loads(line);req=ev.get('requests',[])
   if not req:continue
   k='target'if any(r.get('gar',{}).get('goals') for r in req)else 'auto'
   test='"width_match"'in line
   mismatch=test and '"width_match":false'in line.replace(' ','')
   by[k,'calls']+=1
   if test:
    by[k,'trial']+=1
    if mismatch:
     by[k,'bad']+=1
     bad.append([req[0]['seed'],req[0]['gar'].get('phase'),len(req),'"network_rows":16'in line.replace(' ','')])
   else:by[k,'twelve'if '"network_rows":12'in line.replace(' ','')else'sixteen']+=1
 return {key:{c:by[key,c]for c in ['calls','trial','bad','twelve','sixteen']}for key in ['auto','target']},bad

def report():
    p=W/'throughput-check'
    reports={k:perf(p/k,0)for k in ['prime','lanes-16','lanes-24']}
    pairs=read(p/'pairs.json')
    assert len(pairs)==48 and len({r['seed']for r in pairs})==48 and not any(r['mismatch']or not r['score'] for r in pairs)
    assert len(set(x['bank']for x in reports.values()))==1
    cfg=read(W/'eval-profile.json')
    summary=dict(pairs=pairs,revision=cfg['rev'],selected=cfg['lanes'],test=reports)
    summary['routing'],summary['rejected']=count_width(p)
    assert all(q[3]for q in summary['rejected'])
    summary['start_s']=round(read(p/'model.json')['seconds'],2)
    for k,r in reports.items():
        profile=read(p/k/'0/profile.json')
        r['time_median']=profile['conditions'][0]['timing']
        # Include the same prime seeds in the two warm groups; avoid a second scene draw.
        primary=sorted((p/'prime/0/5').glob('*/result.json'))
        if k=='prime':continue
        pairs_24=[]
        for x in primary:
            a,b=read(x),read(p/k/'0/5'/x.parent.name/'result.json')
            pairs_24.append(all(a[y]==b[y]for y in ('hashes','success','steps')))
        r['cold_equal']=sum(pairs_24)
        r['first24']=len(pairs_24)
    if (W/'task-probe/passed.json').exists():
        summary['pipeline']=[perf(W/'task-probe/lanes-4',t)for t in range(5)]
        assert sum(r['total']for r in summary['pipeline'])==40
        reload=W/'task-probe/reload'
        if (reload/'verified.json').exists():
            summary['reload']=dict(**read(reload/'verified.json'),perf=perf(reload,0),model_seconds=read(reload/'model.json')['seconds'])
        folder=W/'task-probe/lanes-4'
        matched=[]
        for file in (folder/'0/5').glob('*/result.json'):
            a=read(file);b=read(p/'prime/0/5'/file.parent.name/'result.json')
            matched.append((a['success'],a['steps'],a['hashes'])==(b['success'],b['steps'],b['hashes']))
        assert len(matched)==2
        summary['dry_same_as_prime']=sum(matched)
        summary['setup_probe']=[dict(x,task_group=z.parent.parent.name)
                                for z in sorted((W/'task-probe').glob('*/clients-*/check-*.json'))
                                for x in [read(z)]]
    (A/'tuning182.json').write_text(json.dumps(summary,indent=1))
    for k,r in reports.items():
        print(k,r['total'],r['wall'],r['gpu_median_gib'],r['requests_by_rows'],r['differences'])
if __name__=='__main__':report()
