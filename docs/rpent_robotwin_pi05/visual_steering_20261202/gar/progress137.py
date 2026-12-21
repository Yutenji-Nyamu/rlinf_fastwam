"""Evaluate a causal reference clock on held-out expert command trajectories and archived GAR decisions."""
from pathlib import Path
import json, sys
import numpy as np

# Observation index t counts commands already issued. Never consult the future of the query.
def features(u):
    q = u[:,[0,1,2,3,4,7,8,9,10,11,6,13]].astype(float)
    previous = np.maximum(np.arange(len(q))-8,0)
    return np.c_[q, q-q[previous]]


def forecast(now, query, train, times):
    # One vote per demo. Find the closest pose and recent displacement in a local time band.
    ref=np.arange(max(0,now-20),now+21)
    d = ((train[:,ref]-query)**2).sum(-1)
    t = ref[d.argmin(axis=1)]
    votes = d.min(axis=1).argsort()[:5]
    return np.median(times[votes]-t[votes,None]+now,axis=0)


def summary(y, pred):
    diff = np.abs(np.asarray(pred)-np.asarray(y))
    return dict(n=len(diff),mae=round(float(diff.mean()),2),median=round(float(np.median(diff)),2),
                within3=int((diff<=3).sum()),within5=int((diff<=5).sum()))


def main(path):
    saved = np.load(path,allow_pickle=False)
    meta = json.loads(str(saved['meta']))
    keys=['pick','close','align','grab','pull','lift','place']
    clock=[49,64,129,145,195,227,236]
    cut=[0,50,100,100,150,200,200]
    labels=json.loads(Path(__file__).with_name('label114.json').read_bytes())['events']
    y = np.array([[l['spans'][r][1] for r in keys] for l in labels])
    ref = np.stack([features(saved['e'+str(i)])[:221] for i in range(len(y))])
    estimates=[]
    for i in range(len(y)):
        train=np.arange(len(y))!=i
        estimates.append([[forecast(t,ref[i,t],ref[train],y[train])[j] for j,t in enumerate(cut)],
                          np.median(y[train],axis=0).tolist()])
    estimates=np.array(estimates)
    out={}
    for j,r in enumerate(keys):
        out[r]=dict(cut=cut[j],old_reference=clock[j],min_med_max=np.percentile(y[:,j],[0,50,100]).tolist(),
                    fixed=summary(y[:,j],clock[j]),loo_median=summary(y[:,j],estimates[:,1,j]),
                    loo_state=summary(y[:,j],estimates[:,0,j]))
    checks={}
    for k in (0,4):
        rows=[]
        for key,v in meta.items():
            if not key.endswith('_'+str(k)):continue
            a=saved[key]
            seq=np.vstack([v['q'],a[:200,15:29]])
            def closure(j,begin):
                ix=np.where(seq[begin:,j]<=.05)[0]
                return int(ix[0]+begin) if len(ix) else None
            pred=[int(forecast(t,features(seq[:t+1])[-1],ref,y)[j]) for j,t in [(1,50),(3,100)]]
            rows.append((closure(6,1),closure(13,70),*pred))
        checks[k]={}
        for j,r in enumerate(('close','grab')):
            zz=np.array([row for row in rows if None not in row],float)
            checks[k][r]=dict(reference_first_le_005=np.percentile(zz[:,j],[10,50,90]).tolist(),
                fixed=summary(zz[:,j],clock[1+2*j]),median=summary(zz[:,j],np.median(y[:,1+2*j])),
                state=summary(zz[:,j],zz[:,j+2]))
    # Does a state at t=200 still correspond to t=200 in the reference?
    cover={}
    for k in (0,4):
        rows=[]
        for key,v in meta.items():
            if not key.endswith('_'+str(k)):continue
            a=saved[key]
            assert len(a)>=200
            delta=a[199,3]-v['origin'][0][2]
            opening=v['origin'][1][1]-a[199,5]
            goal=next((q[1] for q in v['goals'] if 200<q[0]<=250),'none')
            rows.append((int(key.split('_')[0]),delta*1000,opening*1000,goal,v['win']))
        groups={}
        for name in sorted(set(x[3] for x in rows)):
            group=[x for x in rows if x[3]==name]
            groups[name]=dict(n=len(group),wins=sum(x[4] for x in group),
                    lift_mm=np.round(np.percentile([x[1] for x in group],[0,50,100]),1).tolist(),
                    open_mm=np.round(np.percentile([x[2] for x in group],[0,50,100]),1).tolist())
        cover[k]=groups
    return dict(expert50=out,online_closure=checks,step200=cover)


if __name__=='__main__':
    print(json.dumps(main(sys.argv[1]),indent=1))
