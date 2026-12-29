import json, re
from pathlib import Path
H=Path(__file__).resolve().parents[2]/'handoff182'
def read(x):return json.loads(x.read_text()) if x.is_file() else {}
import statistics as st
Z=H/'x186';T=Z/'turn186';N=H/'native186';out=N/'scores'
med=st.median
def check(t):
 hit=read(out/str(t)/'profile.json')
 rows=[read(p)for p in (out/str(t)/'5').glob('*/result.json')]
 if not rows:return
 task=rows[0]['task']
 def median(row,k):
  return round(med(r[k] for r in row),4)
 a=read(H/'mid182/autonomous/100000'/str(t)/'profile.json')
 r=dict(n=len(rows),x=sum(v['success'] for v in rows),stable=sum(v['stable']for v in rows),x_med_exec=median(rows,'execution_s'),x_med_model=median(rows,'policy_s'),x_med_pixels=median(rows,'pixels_s'),
 x_steps=sum(v['steps']for v in rows),x_ms=round(1000*sum(v['execution_s']for v in rows)/sum(v['steps']for v in rows),2),
 gar_wall=a['wall'],gar_med_exec=a['conditions'][0]['timing']['execution_s'],gar_lanes=a['lanes'])
 z=H/'mid182/native'/task
 if z.exists():
  d=next(z.glob('eval-*'))
  w=[read(u)for u in (z/'episodes').glob('*/result.json')]
  assert set(x['seed']for x in rows)<=set(x['seed']for x in w) and len(w)==48
  r.update(pi_med_exec=median(w,'execution'),pi_med_model=median(w,'policy_wall'),pi_lanes=len(read(d/'exit.json')),pi_wall=round((d/'exit.json').stat().st_mtime-(d/'jobs.json').stat().st_mtime,2))
 if t<4:r.update(x_wall=hit['wall'])
 return r
def recovery(t):
 rows=[read(p)for p in (Z/'servo').glob(str(t)+'-*.json')]
 if not rows:return
 return dict(n=len(rows),stable=sum(r['stable']for r in rows),lost=sum(r['orig_stable']and not r['stable']for r in rows),gained=sum(not r['orig_stable']and r['stable']for r in rows),
 changed=sum(r['ok']!=r['orig']for r in rows),early_mm=round(med(r['object30mm']for r in rows),3),
 med_ik=round(med(r['ik_s']for r in rows),4),orig_exec_ms=round(1000*sum(r['original_s']for r in rows)/sum(r['steps']for r in rows),3),
 fast_ms=round(1000*sum(r['seconds']for r in rows)/sum(r['n']for r in rows),3))

def waves():
 old=read(T/'meta.json')['folder']
 high=read(T/'live.json')['wave']
 summary=[]
 for folder in sorted(out.glob('clients-4-*')):
    assigned=read(folder/'work.json')['jobs']
    stats=[json.loads(l) for l in (folder/'resources.jsonl').read_text().splitlines()]
    start=int(folder.name.rsplit('-',1)[1])/1e9
    last=read(folder/'current.json')
    ids=[]
    failed=[]
    for log in folder.glob('*.log'):
        txt=log.read_text(errors='replace')
        picks=[int(a) for a in re.findall(r'start \d+ 4 (\d+) 5 ',txt)]
        closed=[int(a) for a in re.findall(r'end 4 (\d+) 5 ',txt)]
        ids.extend(closed)
        if 'OutOfMemoryError' in txt:failed.extend(sorted(set(picks)-set(closed)))
    receipts=[read((T/'check'if folder.name==high and [i,[[1,5]]] in assigned else out)/'4/5'/str(i)/'result.json')for i in ids]
    assert all(r.get('seed')==s for r,s in zip(receipts,ids))
    sec=(read(T/'drained.json')['time']-start)if folder.name==old else last['elapsed']
    summary.append(dict(lanes=last['lanes'],n=len(receipts),ids=sorted(ids),elapsed=round(sec,2),
         gpu_peak_mib=[max(r['gpu'][i][1] for r in stats)for i in range(2)],
         min_free_host=round(min(r['free_host_GiB']for r in stats),1),
         oom=failed,steps=sum(r['steps']for r in receipts),
         execution_s=round(sum(r['execution_s']for r in receipts),3)))
 return summary
def report():
    tasks=list(map(check,range(5)))
    ww=waves()
    tasks[-1].update(x_wall=round(sum(row['elapsed']for row in ww),2))
    match=[]
    for p in (T/'check/4/5').glob('*/result.json'):
        before=read(out/'4/5'/p.parent.name/'result.json')
        after=read(p)
        match.append(dict(seed=after['seed'],equal={k:before[k]==after[k] for k in ('success','stable','steps','hashes')},
                     hashes={k:before['hashes'][k]==v for k,v in after['hashes'].items()}))
    quick=[read(p)for p in sorted((Z/'servo').glob('*.json'))]
    return dict(tasks=tasks, scan=ww, repeats=match, replay=list(map(recovery,range(5))), servo=quick)

if __name__=='__main__':print(json.dumps(report()))
