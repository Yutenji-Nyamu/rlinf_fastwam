"""Replay a conditional review allowance. No model calls. Only the audit sees privileged labels."""
from pathlib import Path
import json
import numpy as np
import budget191 as b

def extra(before,after,executed,used,base=10,travel_mm=20):
    """At most two extra decisions, each on a new physical observation."""
    if not (base<=used<base+2 and executed>0):
        return False
    a,c=np.asarray(before),np.asarray(after)
    if a.shape!=(40,) or c.shape!=(40,) or not np.isfinite([a,c]).all():
        return False
    for g,pos in [(6,26),(13,33)]:
        closed=c[g]<.5
        if closed!=(a[g]<.5):
            return True
        if closed and np.linalg.norm(c[pos:pos+3]-a[pos:pos+3])*1000>=travel_mm:
            return True
    return False

def replay(rows,base=10,mm=20):
    selected=[]
    for r in rows:
        if r['n']<base:continue
        start,kind,executed=r['timeline'][base-1]
        cut=start+executed
        # A task that just ended has no new request. No grants for redrawing in place.
        if not executed or cut==r['end']:continue
        folder=b.V/'ten-mid-gar187-five-100000'/f"{r['t']}-{r['s']}-pi"
        with np.load(folder/'executed.npz')as f:
            start_state,end_state=f['states'][[start,cut]]
        ok=extra(start_state,end_state,executed,base,base,mm)
        # Outcomes and object height are diagnostic labels only.
        selected.append(dict(t=r['t'],s=r['s'],grant=ok,at=cut,
                             below=(r['drop'] is not None and r['drop']<=cut),actual=r['a'],
                             was_saved=bool(r['a'] and not r['p']),was_lost=bool(r['p']and not r['a'])))
    return selected

def summary(xs):
    return [len(xs)]+[sum(r[k]for r in xs) for k in ('below','actual','was_saved','was_lost')]

def verify():
    z=np.zeros(40);z[6]=z[13]=1
    k=z.copy();k[6]=0
    m=k.copy();m[26]=.025
    v=k.copy();v[33]=.1
    assert extra(z,k,1,10) and extra(k,z,1,11) and extra(k,m,20,10)
    assert not extra(k,m,20,12) and not extra(k,m,0,11)
    assert not extra(k,v,20,10) and not extra(k,k,20,10)

if __name__=='__main__':
    verify()
    folder=b.W/'priority191'
    rows=b.read(folder/'physics-audit.json')
    assert len(rows)==240 and all(not r['base_error']for r in rows)
    # Apply the same rule twice where the real ninth and tenth decisions are on file.
    for mm in (10,20,30):
        first={(v['t'],v['s']) for v in replay(rows,8,mm)if v['grant']}
        second=[v for v in replay(rows,9,mm)if (v['t'],v['s'])in first]
        print('8+2 replay',mm,len(first),len(second),sum(v['grant']for v in second),
              'original wins missing tenth',[(v['t'],v['s'])for v in second if not v['grant'] and v['actual']])
    for base,mm in ((8,20),(9,20),(10,10),(10,20),(10,30)):
        items=replay(rows,base,mm)
        grants=[r for r in items if r['grant']]
        print('base',base,'mm',mm,'all',summary(items),'new obs',summary(grants))
        if (base,mm)==(10,20):
            print('cases',[(r['t'],r['s']) for r in grants])
            (folder/'eligibility.json').write_text(json.dumps(items))
