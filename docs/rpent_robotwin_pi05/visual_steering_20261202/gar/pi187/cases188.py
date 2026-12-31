"""Offline paired audit, saved pi187 tapes only. Takes the historical failuremap186.py path."""
import json,sys,gzip,collections
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
H=R.parents[1]/'handoff182'
T=H/'pi187'
S=H/'astra187/v2/serial187'
M=T/'mid50'
O=S/'ten-mid-gar187-five-50000'
sys.path.insert(0,str(Path(sys.argv[1]).parent))
from failuremap186 import diagnose
def doc(f):return json.loads(f.read_bytes())
def read(f):
    with np.load(f)as q:return [q[k] for k in ['commands','states','world']]
def cmp(x,y):
    d=np.max(np.abs(x[:min(len(x),len(y))]-y[:min(len(x),len(y))]),axis=1)
    ids=np.flatnonzero(d>1e-5)
    return int(ids[0]+1) if len(ids) else None
def movement(w,i,k=0):
    a=w[min(i,len(w)-1),k]-w[0,k]
    return [round(float(v)*1000,1)for v in a]
def goal(g,x,y):
    j=g['slot']-1;c=g['offset'];v=np.array(g['values']);sl=slice(c,c+len(v))
    d=v-x[j,sl]
    return [j+1,c,round(float(np.linalg.norm(d)),5),round(float(np.linalg.norm(v-y[j,sl])),5)]
def one(row):
    t,s,p,f,a,c,v=row
    d=O/f'{t}-{s}-pi'
    r=doc(d/'result.json')
    assert r['revision']==report['sha256'] and int(r['success'])==a and r['calls']==c
    x,st,w=read(d/'executed.npz')
    assert len(w)==len(st)==len(x)+1
    info,stage=diagnose(t,w,st)
    other=[];rx=[]
    for name,ok in [('autonomous',p),('reaction',f)]:
        loc=M/name/str(t)/'5'/str(s)
        rr=doc(loc/'result.json')
        assert rr['checkpoint']==r['revision'] and rr['success']==bool(ok)
        act,q,obj=read(loc/'tape.npz')
        assert np.allclose(w[0],obj[0],atol=1e-5)
        if not other:
            with np.load(loc/'tape.npz') as raw:
                first=float(abs(raw['proposal'][0]-np.load(d/'frame-000.npy')).max())
        other.append([len(act),cmp(x,act),diagnose(t,obj,q)[1],np.round((obj[:,:,2]-obj[0,:,2]).max(0)*1000,1).tolist()])
        if name=='reaction':
            for ln in (loc/'reaction.jsonl').read_text().splitlines():
                rec=json.loads(ln);dec=rec.get('decision')or{}
                if dec:
                    rx.append([rec.get('start'),dec.get('route'),dec.get('reason'),dec.get('cut'),rec.get('outcome')])
                else:
                    trial=rec.get('first')or{}
                    rx.append([rec.get('start'),'+'.join(sorted(set(str(e.get('role'))for e in trial.get('goals',[])))) or 'none',
                               trial.get('success'),len(trial.get('goals',[])),rec.get('accepted')])
    history=[]
    for i,h in enumerate(r['history']):
        fr=np.load(d/f'frame-{i:03d}.npy')
        out=np.load(d/f'applied-{i:03d}.npy')
        k=h['start']
        cmd=h['commit'];answer=h['answer']
        end=h['next']!='review_updated_plan'
        if end:
            n=min(len(x)-k,160)
            assert np.allclose(out[:n],x[k:k+n],atol=1e-5),(t,s,i,float(abs(out[:n]-x[k:k+n]).max()))
        else:
            assert np.array_equal(out,np.load(d/f'frame-{i+1:03d}.npy'))
        history.append(dict(start=k,ver=h['version'],next=h['next'],decision=answer['decision'],style=answer['style'],
            count=len(cmd['goals']),status=cmd['status'],bad=len(cmd['rejected']),soft=len(cmd['adjusted']),
            in_count=len(h['goals']),note=answer['note'],edits=answer['edits'],
            response=[goal(z,fr,out)for z in cmd['goals']],
            goal_t=[int(z['slot'])for z in cmd['goals']], step=k+min(len(x)-k,160) if end else None,
            maxZ=[round(float(a)*1000,1)for a in (w[k:min(k+161,len(w)),:,2]-w[0,:,2]).max(0)] if end else [],
            dz=[movement(w,k+160,j)[2] for j in range(w.shape[1])] if end else []))
    return dict(t=t,seed=s,p=p,f=f,a=a,n=c,third=v,length=len(x),initial=first,physical=info,stage=stage,peers=other,rules=rx,hist=history)
report=doc(M/'paired-report.json')
assert len(report['rows'])==240
rows=[one(r)for r in report['rows']]
with gzip.open(R/'cases50.json.gz','wt',encoding='utf8')as fp:json.dump(rows,fp,ensure_ascii=False,allow_nan=False)
print('cases, failures, reviews, size',len(rows),sum(not r['a']for r in rows),sum(len(r['hist'])for r in rows),(R/'cases50.json.gz').stat().st_size)
