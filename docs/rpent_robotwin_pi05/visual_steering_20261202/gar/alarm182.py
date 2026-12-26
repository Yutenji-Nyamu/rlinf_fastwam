"""Shadow study of decision time. The live rule consumes only the opening command and encoders."""
from pathlib import Path
import json,sys,os
import numpy as np
from measure182 import A,V,alert
def monitor(u,gap):
    # Each incoming sample is in mm, after executing that index. Exit at deliberate opening.
    t0=None;history=[];small=0;reading=None;slip=None
    for t,(c,w)in enumerate(zip(u,gap),1):
        if c>=.20:
            if t0 is not None:break
            continue
        if t0 is None:t0=t
        small=small+1 if w<12.0 else 0
        if small==3 and reading is None:reading=t
        if len(history)>=6 and slip is None:
            # Change relative to a stable held width. Ignore initial closing movement.
            base=history[-6:]
            if min(base)>12 and max(base)-min(base)<1.0 and w<min(base)-3:slip=t
        history.append(w)
    return dict(narrow=reading,drift=slip,first=min([v for v in (reading,slip)if v],default=None))
def when():
    sys.path[:0]=[str(V),str(A.parent)]
    from vision181 import rootof,key,read,H
    obs={r['tag']:r for r in read(A/'measure182_detail.json')}
    rows=[]
    for case in read(V/'scan.json'):
        tag=key(case);a=obs[tag]
        with np.load(A/'encoders'/(tag+'.npz'))as enc:
            action=enc['controls'][:,6]
            gap=1000*enc['fingers'][1:].sum(axis=1)
        times=monitor(action,gap)
        assert times['narrow']==a['12']==alert(action,gap,12)
        row=dict(tag=tag,won=a['win'],style=case['style'],rescue=a['rescue'],issue=a['prior'],remaining=a['remaining'],**times)
        row['divergence']=None
        if case['from_direct']:
            # The old reaction labels are not passed to the rule.
            folder=H/'rollouts'/case['label']/'formal/A'/('seed-'+str(case['seed']))
            with np.load(rootof(case)/'executed142.npz')as f,np.load(folder/'executed142.npz')as other:
                x,y=f['issued14'],other['issued14']
                n=min(len(x),len(y))
                different=np.flatnonzero(abs(x[:n]-y[:n]).max(axis=1)>1e-6)
                row['divergence']=int(different[0])if len(different)else (n if len(x)!=len(y)else None)
                if a['remaining']:
                    pos=f['object_xyz'];ref=f['left_tcp_xyz']
                    drop=np.flatnonzero(pos[:,2]<pos[0,2]-.03)
                    row['below_start']=int(drop[0]+1)if len(drop)else None
                    at=times['first']
                    if at:row['at_alarm']=dict(vertical_mm=round(float((pos[at-1,2]-pos[0,2])*1000),1),
                              planar_to_ee_mm=round(float(np.linalg.norm((pos[at-1]-ref[at-1])[:2])*1000),1))
        rows.append(row)
    def count(sub):
        target=[r for r in sub if r['remaining']]
        methods={}
        for k in ('narrow','drift','first'):
            found=[r for r in target if r[k]is not None]
            methods[k]=dict(hits=len(found),on_success=sum(r['won']and bool(r[k])for r in sub),
                in_time=sum(r['divergence']is not None and r[k]<=r['divergence']for r in found))
        return dict(success=sum(r['won']for r in sub),n=len(sub),target=len(target),**methods)
    report={s:count([r for r in rows if r['style']==s])for s in sorted(set(r['style']for r in rows))}
    report['total']=count(rows)
    assert report['total']['target']==14 and report['total']['success']==725
    v=dict(report=report,problem=[r for r in rows if r['remaining']])
    print(report['total'],flush=True)
    (A/'alarms182.json').write_text(json.dumps(v,indent=1))
    (A/'alarm-log182.json').write_text(json.dumps(rows))
if __name__=='__main__':when()
