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
        return dict(n=len(sh),ok=sum(r['success'] for r in sh),hold=sum(r['success']and r['stable']for r in sh),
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
    return dict(time=time.strftime('%F %T %z'),count_traces=len(traces),reviewed=sum(map(len,traces.values())),duplicates=0,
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
