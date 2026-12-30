"""Measure actual feedback edits from same image, same seed and unmodified before/after plans."""
from cohort187 import *
import numpy as np,hashlib
from scipy.spatial.transform import Rotation
sys.path[:0]=[str(M/'xlong186'),str(M/'xplus186'),str(M/'five182'),str(M)]
from xdata import FK
from goals186 import sparse
from xmodel import encode

def metric(command,goal):
    err=np.linalg.norm(goal[:3]-command[:3])
    rot=Rotation.from_quat([command[3:7],goal[3:7]])
    return dict(position_mm=float(err*1000),rotation_deg=float(np.rad2deg((rot[0].inv()*rot[1]).magnitude())))
def row(fk,r):
    t,s=r['t'],r['seed'];folder=path(t,s)
    rec=read(folder/'result.json')
    if not any(c['request']['gar']['goals'] for c in rec['events']):return []
    with np.load(folder/'tape.npz',allow_pickle=False)as z:
        arrays={k:z[k]for k in ('raw','inputs16','proposal','outputs20')}
    for k,v in arrays.items():assert hashlib.sha256(v.tobytes()).hexdigest()==rec['hashes'][k]
    result=[]
    for ci,c in enumerate(rec['calls']):
        first,end=c['raw'];events=rec['events']
        req=events[first]['request']
        for j in range(first,end):
            updated=events[j]['request'];goals=updated['gar']['goals']
            if not goals:continue
            assert j>first and not req['gar']['goals']
            assert updated['noise_seed']==req['noise_seed'] and updated['call']==req['call']
            assert np.array_equal(arrays['inputs16'][first],arrays['inputs16'][j])
            accepted=updated==c['decision']
            if accepted:assert np.array_equal(arrays['proposal'][ci],arrays['raw'][j])
            v,m=sparse(fk,goals)
            for g in goals:
                slot=g['slot']-1;offset=g['offset'];side=int(offset>=7)
                sl=slice(side*8,side*8+8);xsl=slice(side*10,side*10+10)
                q=np.zeros(14)
                q[offset:offset+len(g['values'])]=g['values']
                target=fk.ee(q)
                target=target[sl]
                old=arrays['raw'][first,slot,sl];new=arrays['raw'][j,slot,sl]
                a=dict(t=t,seed=s,call=updated['call'],slot=g['slot'],arm=side,role=g['role'],edited=accepted,
                       success=r['reactive'],auto=r['autonomous'],executed=accepted and c['end']-c['start']>slot)
                if offset in (0,7):
                    assert np.array_equal(encode(fk.ee(q))[xsl][:9],v[slot,xsl][:9])
                    to=target[:3]-old[:3];delta=new[:3]-old[:3];sq=to@to
                    a.update(position=True,before=metric(old,target),after=metric(new,target),moved_mm=float(np.linalg.norm(delta)*1000),
                             response=float((delta@to)/sq) if sq>1e-12 else None)
                else:
                    assert encode(fk.ee(q))[xsl][-1]==v[slot,xsl][-1]
                    a.update(position=False,requested=float(target[-1]),before=float(old[-1].clip(0,1)),
                             after=float(new[-1].clip(0,1)),initial_closed_score=float(arrays['outputs20'][first,slot,xsl][-1]),
                             final_closed_score=float(arrays['outputs20'][j,slot,xsl][-1]))
                result.append(a)
    return result
if __name__=='__main__':
    fk=FK()
    out=[event for r in read(D/'cohort.json')['rows']for event in row(fk,r)]
    print('all',len(out),Counter((e['position'],e['edited'])for e in out))
    save(D/'response187.json',out)
