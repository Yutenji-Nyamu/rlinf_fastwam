"""Pair direct, historical preview and camera-only release interventions.
Trigger once per episode and count successes through the changed chunk only.
"""
from vision181 import HERE,read,triggered,key
import csv,json
import numpy as np
modes=('direct_open','guided')

def score():
    data=read(HERE/'scan.json')
    models={key(i):i for i in read(HERE/'models/result.json')}
    original={key(i):i for i in read(HERE.parent/'round180watch/watch180_score.json')['trials']}
    assert set(original)=={key(i)for i in data if i['from_direct']}
    assert {key(i) for i in data if triggered(i)}==set(models)
    rows=[]
    for case in data:
        id_=key(case)
        tr=triggered(case)
        s=case['seen'][-1]
        o=original.get(id_,{})
        item=dict(style=case['style'],seed=case['seed'],official=int(case['official']),
               direct=int(case['direct']),length=case['length'],checked=len(case['seen']),
               first_change=o.get('t',''),first_reason=o.get('reason',''),trigger=int(tr),
               trigger_t=s['start']if tr else '',edge='',gap_mm='',late=0,narrow=0,slot='',
               targeted='',peak='',direct_open='',direct_open_stable='',direct_open_steps='',
               guided='',guided_stable='',guided_steps='')
        if tr:
            r=s['rule'];m=models[id_]
            assert m['max_error']<1e-5 and r['action']+1==m['slot']
            item.update(edge=r['edge'],gap_mm=r['radial_mm'],late=int(r['late']),narrow=int(r['narrow']),
                        slot=m['slot'],targeted=round(m['guided'],5),peak=round(m['peak'],5))
            for name in modes:
                result=read(HERE/'trials'/(id_+'-'+name+'.json'))
                assert key(result)==id_ and result['err']<1e-5 and result['slot']==m['slot'] and result['t']==s['start']
                item[name]=int(result['success'])
                item[name+'_stable']=int(result['success'] and result['stable'])
                item[name+'_steps']=result['steps']
        rows.append(item)
    with (HERE/'vision181_cases.csv').open('w',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    def stats(q):
        yes=[r for r in q if r['trigger']]
        saved=[r for r in q if r['official'] and not r['direct']]
        ref=[r for r in q if r['first_change']!='']
        result=dict(total=len(q),official=sum(r['official']for r in q),direct=sum(r['direct']for r in q),
                    checked=sum(r['checked'] for r in q),changed=len(ref),
                    trigger=len(yes),prior_changed=sum(r['trigger'] for r in ref),
                    exact_timing=sum(r['trigger_t']==r['first_change']for r in ref),
                    prior_rescue=len(saved),prior_rescue_flagged=sum(r['trigger']for r in saved),
                    narrow=sum(r['narrow']for r in yes),late=sum(r['late']for r in yes),
                    both=sum(r['narrow']and r['late'] for r in yes),
                    prior_triggered=sum(r['official']for r in yes),direct_triggered=sum(r['direct']for r in yes),
                    direct_by_chunk=sum(r['direct'] and r['length']<=r['trigger_t']+100 for r in yes),
                    targeted=sum(r['targeted']>.8 for r in yes),peak=sum(r['peak']>.8 for r in yes))
        for mode in modes:
            gains=sum(r[mode]and not r['direct'] for r in yes)
            unresolved=sum(r['direct']and not r[mode] for r in yes)
            diffs=[r['length']-r[mode+'_steps']for r in yes if r['direct'] and r[mode]and r['late']]
            result[mode]=dict(ok=sum(r[mode]for r in yes),stable=sum(r[mode+'_stable']for r in yes),
                   wins=gains,unresolved=unresolved,
                   reproduced=sum(bool(r['trigger']and r[mode])for r in saved),
                   retained=sum(r['direct']and r[mode]for r in yes),
                   kept=sum(r['direct']and not r['trigger']for r in q),
                   lower_bound=result['direct']+gains-unresolved,
                   late_wins=sum(r[mode]for r in yes if r['late']),
                   late_matched=len(diffs),late_median_saved=float(np.median(diffs))if diffs else None)
        return result
    out={s:stats([r for r in rows if s=='all' or r['style']==s]) for s in ('all','normal','fast','careful','lift_high')}
    out['timing_ms']=np.percentile([r['ms'] for d in data for r in d['seen']],[50,95]).round(4).tolist()
    out['proposal_error']=max(d['max_error']for d in models.values())
    out['prefix_error']=max(read(k)['err']for k in (HERE/'trials').glob('*.json'))
    (HERE/'vision181_summary.json').write_text(json.dumps(out,indent=1))
    print(out['all'])
if __name__=='__main__':score()
