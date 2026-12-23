"""Snapshot of the dedicated 16/24 comparison, rule trials and real 45k resumption."""
import time,statistics as st,json
from switch155 import S,M,BASE,NOW,W,write,read,TEST
from pathlib import Path
from collections import Counter
med=lambda x:round(st.median(x),3)
def verified(width):
    out=read(TEST/f'w{width}'/'verified.json')
    cases=[c for r in out['reports']for c in r['cases']]
    assert len(cases)==96 and all(c['exact']for c in cases)
    return dict(fully_matched=len(cases),samples={k:sum(c['matched'][k]for c in cases)for k in cases[0]['matched']})
def actual():
    timeline=[json.loads(r) for r in (W/'actual.jsonl').read_bytes().splitlines()]
    start=timeline[0][0];t=time.time()
    cfg=read(NOW/'plan.json')
    count=[];done=[];recent=[];entries=[]
    for e in cfg['entries']:
        out=Path(e['out']);rec=list(out.glob('seed-*/group141.json'))
        rows=[read(p)for p in rec if p.stat().st_mtime>start]
        done+=rows;count.append(len(rec))
        for case in rec:
            assert (case.parent/'executed142.npz').exists() and (case.parent/'review142.mp4').stat().st_size>0
        entries.append(dict(n=len(rec),success=sum(read(p.parent/'result.json')['native_success']for p in rec)))
        recent.extend(json.loads(l)for f in out.glob('batches-g*.jsonl') if 'pre155' not in f.name for l in f.read_bytes().splitlines() if l.endswith(b'}'))
    from collections import Counter
    done_calls=0;old_trials=0;lanes=set();missing=[];preview_errors=[]
    for e in cfg['entries']:
        out=Path(e['out'])
        req=Counter(x['seed'] for f in out.glob('batches-g*.jsonl') for l in f.read_bytes().splitlines()if l.endswith(b'}') for x in json.loads(l)['requests'])
        for f in out.glob('seed-*/group141.json'):
            seed=int(f.parent.name.split('-')[1])
            if f.stat().st_mtime>t:continue
            trials=[json.loads(v) for v in (f.parent/'reaction.jsonl').read_bytes().splitlines()]
            calls=sum(x['extra_calls']+1 for x in trials)
            if req[seed]!=calls:missing.append([e['budget'],seed,calls,req[seed]])
            done_calls+=calls
            old_trials+=int(f.stat().st_mtime<start)
            if any(r['decision'].get('reason')=='preview_error'for r in trials):preview_errors.append([e['budget'],seed])
            if f.stat().st_mtime>=start:lanes.add(read(f)['lane'])
    aa=[r['requests'][0]['gar_audit']for r in recent if r['requests']]
    return dict(preserved=old_trials,matched_requests=done_calls,differences=missing,preview_errors=preview_errors,
        row4=sum(a.get('network_rows')==4 for a in aa),paired_checks=sum(a.get('shadow4',False)for a in aa),
        paired_mismatch=sum(a.get('width_match') is False for a in aa),
        at=time.strftime('%Y-%m-%d %T %z'),since_switch=round(t-start,2),
         lanes=list(map(len,cfg['lanes'])),count=count,groups=entries,outputs_after_switch=len(done),
         lanes_completed_one=len(set(c['lane']for c in done)),
         initial=[38,33,28,24],peak_mib=[max(x[k][0]for x in timeline)for k in (2,3)],
         current_free_ram_mib=timeline[-1][1],min_free_ram_mib=min(x[1]for x in timeline),
         batches=len(recent),batch_histogram=dict(Counter(len(r['requests']) for r in recent)),
         gpu_inference_s=round(sum(b['seconds']for b in recent),3),new_group_run_s=round(sum(v['run'] for v in done),3),
         new_group_build_s=round(sum(v['build'] for v in done),3))
def outlier():
    start=json.loads((W/'actual.jsonl').open().readline())[0]
    cases=[(read(p)['run'],e['budget'],p)for e in read(NOW/'plan.json')['entries']for p in Path(e['out']).glob('seed-*/group141.json')if p.stat().st_mtime>start]
    duration,k,p=max(cases)
    v=read(p.parent/'result.json')
    decisions=[]
    for r in map(json.loads,(p.parent/'reaction.jsonl').read_bytes().splitlines()):
        d=r['decision']
        decisions.append([r['start'],r['outcome'],d['route'],d.get('reason'),d.get('cpu_s',0) if d.get('first',r['start'])==r['start']else 0])
    return dict(seconds=duration,seed=v['seed'],channel=k,success=v['native_success'],steps=v['steps'],decisions=decisions,timed_s=round(sum(d[-1]for d in decisions),2))
def summarize():
    rows=[read(p)for p in sorted((M/'rule-samples155').glob('*.json'))]
    assert len(rows)==21
    trial={}
    for key in sorted(set(x[3]for x in rows)):
        part=[r for r in rows if r[3]==key]
        trial[key]=dict(n=len(part),before=med(v[4][0]for v in part),after=med(v[4][1]for v in part),
          avoided=sum(len(v[5][0])-len(v[5][1])for v in part))
    return dict(slowest=outlier(),gates=read(M/'gates155.json'),comparison=read(W/'choice.json'),exact={w:verified(w) for w in (16,24)},
        formal=actual(),future=read(W/'future.json'),extra=read(W/'careful.json'),
        decision_times=trial,raw_decisions=rows)
if __name__=='__main__':
    a=summarize();write(M/'proof155.json',a);print('snapshot',a['formal'],flush=True)
