"""Check alternative timing and estimate if the target is missed only by a few slots."""
from response187 import *
def analyze(r,fk):
    t,s=r['t'],r['seed']
    folder=path(t,s)
    rec=read(folder/'result.json')
    if not any(c['decision']['gar']['goals']for c in rec['calls']):return []
    with np.load(folder/'tape.npz',allow_pickle=False)as z:
        arrays={k:z[k]for k in ('raw','inputs16','proposal','outputs20','commands','states','world')}
    for k,v in arrays.items():assert hashlib.sha256(v.tobytes()).hexdigest()==rec['hashes'][k]
    result=[]
    for ci,c in enumerate(rec['calls']):
        first,end=c['raw'];events=rec['events']
        req=events[first]['request']
        for j in range(first,end):
            updated=events[j]['request'];goals=updated['gar']['goals']
            if not goals or updated!=c['decision']:continue
            assert j>first and not req['gar']['goals']
            assert updated['noise_seed']==req['noise_seed'] and updated['call']==req['call']
            assert np.array_equal(arrays['inputs16'][first],arrays['inputs16'][j])
            n=c['end']-c['start']
            assert np.array_equal(arrays['commands'][c['start']:c['end']],arrays['raw'][j,:n])
            for g in goals:
                slot=g['slot']-1;offset=g['offset'];side=int(offset>=7);idx=side*8
                entry=dict(t=t,seed=s,role=g['role'],arm=side,slot=slot+1,call=updated['call'],start=c['start'])
                q=np.zeros(14);q[offset:offset+len(g['values'])]=g['values']
                goal=fk.ee(q)[idx:idx+8]
                for key,h in [('before',first),('after',j)]:
                    plan=arrays['raw'][h]
                    if offset in (0,7):
                        errors=np.linalg.norm(plan[:,idx:idx+3]-goal[:3],axis=1)*1000
                        k=np.arange(160)
                        entry[key]=dict(absolute=float(errors[slot]),
                                        best2=float(errors[abs(k-slot)<=2].min()),
                                        best5=float(errors[abs(k-slot)<=5].min()),
                                        best10=float(errors[abs(k-slot)<=10].min()),
                                        best_valid=float(errors[:n].min()),best_valid_slot=int(errors[:n].argmin()+1))
                    else:
                        open_=goal[7]>.5
                        matches=((plan[:,idx+7]>0)==open_)
                        entry[key]=dict(open_=bool(open_),matches=bool(matches[slot]),first=next((k+1 for k in range(slot,160) if matches[k]),None))
                entry['executed_length']=n
                result.append(entry)
    return result
if __name__=='__main__':
    fk=FK()
    rows=[x for r in read(D/'cohort.json')['rows']for x in analyze(r,fk)]
    assert len(rows)==63
    save(D/'timing187.json',rows)
