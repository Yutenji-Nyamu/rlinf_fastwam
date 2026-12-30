"""Separate accepted-protocol outcomes from retained development results."""
from pathlib import Path
from collections import Counter
import json,time,statistics as st
def read(p):return json.loads(p.read_bytes())
def avg(seq):
    return round(st.mean(seq),3) if len(seq) else None
def collect(v):
    found={};traces={};old={};rates={}
    for where in ['ahead187','live','matched187']:
        for file in (v/where).glob('*/trace.json'):
            key=file.parent.name
            try:rows=read(file)
            except FileNotFoundError:continue
            if not rows:continue
            outcome=file.with_name('result.json')
            if not file.with_name('protocol187.json').exists():
                if outcome.exists():old[key]=read(outcome)
                continue
            if key in traces:
                assert where=='live' and not (v/'ahead187'/key).exists()
                traces.pop(key)
            assert [h['start'] for h in rows]==[i*160 for i in range(len(rows))],key
            assert all(h['answer'].get('protocol')=='onepass187' and 'commit'in h for h in rows),key
            traces[key]=rows
            if not outcome.exists():continue
            r=read(outcome)
            assert r['protocol']=='onepass187' and (r['steps']+159)//160==len(rows)==r['calls']==r['windows'],key
            assert key==f"{r['t']}-{r['seed']}-{r['policy']}"
            found[key]=r
    def per(sh):
        rows=[h for r in sh for h in r['history']]
        totals={k:sum(h['answer']['usage'].get(k,0)for h in rows if not h.get('cached'))for k in ('input_tokens','cached_input_tokens','output_tokens')}
        return dict(n=len(sh),ok=sum(r['success'] for r in sh),hold=sum(bool(r['success']and r['stable'])for r in sh),settle_checked=sum(r.get('stable')is not None for r in sh),
                    calls=len(rows),hits=sum(bool(h.get('cached'))for h in rows),tokens=totals,
                    mean_seconds=avg([r['wall'] for r in sh]),mean_calls=avg([len(r['history'])for r in sh]),
                    decisions=dict(Counter(h['commit']['status'] for h in rows)),
                    tasks=[[sum(int(r['t'])==i and r['success']for r in sh),sum(int(r['t'])==i for r in sh)]for i in range(5)])
    def case(r):
        h=r['history']
        return dict(calls=len(h),most=max(Counter(k['start']for k in h).values()),steps=r['steps'],ok=r['success'],hold=r['stable'],seconds=round(r['wall'],2))
    head={k:dict(before=case(old[k]) if k in old else None,after=case(found[k])if k in found else None,
            starts=[h['start'] for h in traces.get(k,[])])for k in ['1-70-pi','0-53-x','2-129-pi']}
    paired={k[:-3]for k in found if k.endswith('-pi')and k[:-3]+'-x'in found}
    # Aggregate only finished episodes. Legacy results never enter the scoreboard.
    def cost_by_task(seq):
        stats=[]
        for i in range(5):
            r=per([d for d in seq if d['t']==i])
            n=r['n']
            c=r['tokens']
            stats.append(dict(t=i,n=n,ok=r['ok'],hold=r['hold'],calls=r['mean_calls'],seconds=r['mean_seconds'],
                avg_input=round(c['input_tokens']/n) if n else None,
                avg_cached=round(c['cached_input_tokens']/n) if n else None,
                avg_output=round(c['output_tokens']/n) if n else None))
        return stats
    task_costs={s:cost_by_task([r for r in found.values() if r['policy']==s])for s in ['pi','x']}
    rerun={}
    for s in ['pi','x']:
        ids=sorted(k for k in old.keys()&found.keys() if k.endswith('-'+s))
        by_side={}
        for label,table in [('before',old),('after',found)]:
            sample=[table[k]for k in ids]
            repeated=[r['calls']-len(set(h['start']for h in r['history']))for r in sample]
            by_side[label]=dict(n=len(sample),ok=sum(r['success']for r in sample),
                    stable=sum(bool(r['success']and r['stable'])for r in sample),settle_checked=sum(r.get('stable')is not None for r in sample),calls=sum(r['calls']for r in sample),
                    repeats=sum(repeated),wall_sum_s=round(sum(r['wall']for r in sample),2),
                    input_tokens=sum(h['answer']['usage']['input_tokens']for r in sample for h in r['history']))
        by_side['rescued']=[k for k in ids if not old[k]['success'] and found[k]['success']]
        by_side['lost']=[k for k in ids if old[k]['success'] and not found[k]['success']]
        rerun[s]=by_side
    allocation=[dict(t=i,n=len(ids),both=sum(found[k+'-pi']['success'] and found[k+'-x']['success'] for k in ids),
          pi=sum(found[k+'-pi']['success'] for k in ids),x=sum(found[k+'-x']['success'] for k in ids))
          for i in range(5)for ids in [[k for k in paired if k.startswith(f'{i}-')]]]
    assert sum(a['n']for a in allocation)==len(paired)
    return dict(task_costs=task_costs,rerun=rerun,same_seeds=allocation,time=time.strftime('%F %T %z'),count_traces=len(traces),reviewed=sum(map(len,traces.values())),duplicates=0,
        results={s:per([r for r in found.values()if r['policy']==s])for s in ('pi','x')},
        ids=sorted(found),matched=len(paired),matched_success={s:sum(found[k+'-'+s]['success']for k in paired)for s in ['pi','x']},
        old_excluded=len(old),replaced=len(found.keys()&old.keys()),focus=head)
if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]/'handoff182/astra187/v2'
    ob=collect(root)
    temp=root/'canonical187.tmp'
    temp.write_text(json.dumps(ob,indent=1))
    temp.replace(root/'canonical187.json')
    ob.pop('ids')
    print(json.dumps(ob))
