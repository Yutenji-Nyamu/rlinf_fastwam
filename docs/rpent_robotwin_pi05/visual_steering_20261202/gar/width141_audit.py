"""Compare a first-chunk, two-finger width measurement with independent later observations."""
from collections import Counter
from pathlib import Path
import json,sys
import numpy as np
from route141_audit import dataset

def longest(mask):
    idx=np.flatnonzero(np.r_[True,~mask,True])
    return int(np.max(np.diff(idx))-1)

def summarize(p):
    trace=json.loads((p/'width141.json').read_bytes())
    assert len(trace)==768

    post=json.loads((p/'width141_post.json').read_bytes()) if (p/'width141_post.json').exists() else {}
    more=json.loads((p/'width141_more.json').read_bytes())
    guard=json.loads((p/'width141_guard.json').read_bytes())
    result={}
    details={}
    early=Counter()
    late=Counter()
    both=Counter()
    max_error=0.
    for key,q,w,original,_ in dataset(p):
        v=trace[key]
        max_error=max(max_error,v['error'])
        warned=bool(v['warn'])
        held=(w[201:,17]==3)&(q[201:,6]>.85)
        span=longest(held)
        assert int(w[50,17])==v['contact50'] and int(w[100,17])==v['contact100']
        # Post-hoc signs only, not available to the first-chunk detector.
        risk=bool(v['r100'])
        initial='original_success' if original else 'original_failure'
        k=key.split('_')[0]
        row=result.setdefault(k,Counter())
        row[initial]+=1
        row['alert']+=int(warned)
        row['on_success']+=int(original and warned)
        row['after_closure_over']+=int(risk)
        row['over_missed']+=int(risk and not warned)
        row['warn_no_later_over']+=int(not risk and warned)
        row['late_5_actions']+=int(span>=5)
        row['late_missed']+=int(span>=5 and not warned)
        extra=more[key] if warned else {}
        if warned:
            check=guard[key]['early']
            assert check['warn'] and extra['early']['closed_mm']==check['closed_mm']
        confirmed=bool(warned and check['change_axis'])
        row['confirmed']+=int(confirmed)
        row['confirmed_on_success']+=int(confirmed and original)
        row['confirmed_miss_r100']+=int(risk and not confirmed)
        row['confirmed_but_clear_r100']+=int(not risk and confirmed)
        if warned or risk or span>=5:
            info=details[key]=dict(**v,original=bool(original),late_consecutive=span)
            if warned:
                info['guard']=check
                info['original_post']=post[key] if key in post else extra['original']
                if 'counter' in extra:info['alternative']=extra['counter']
        early['dual_contact']+=int(v['contact50']==3)
        for limit in [0,1,2,3,4]:
            if v['contact50']==3 and v['min50']>limit:both[limit]+=1
        for n in [1,3,5,10,20]:
            if span>=n:late[n]+=1
    return dict(counts=result,max_error=max_error,at_50=early,
                dual_contact_and_over_mm=both,late_contact_runs=late,checks=dict(sorted(details.items())))

if __name__=='__main__':
    print(json.dumps(summarize(Path(sys.argv[1])),indent=1))
