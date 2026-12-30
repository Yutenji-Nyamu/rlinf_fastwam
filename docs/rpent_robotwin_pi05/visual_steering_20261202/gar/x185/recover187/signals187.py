"""Prefix-only alarms. No access to subsequent frames, stable labels or future success.
Post-hoc tape outcomes are joined externally to report detection rates.
"""
import numpy as np
def first(mask):
    ids=np.flatnonzero(mask)
    return int(ids[0])if len(ids)else None
def signals(t,w,s):
    n=len(s);z=w[:,:,2]-w[0,:,2];q=s[:,:14]
    c=[first(q[:,i]<.5)for i in (6,13)]
    alerts={}
    def emit(name,when):
        if when is not None and when<n:alerts[name]=int(when)
    if t==0:
        lag=np.linalg.norm(q[:,:6]-s[:,14:20],axis=1)
        if n>=10:
            for m in [10,20]:
                k=first(np.convolve((lag>.2).astype(int),np.ones(m),mode='valid')==m)
                if k is not None:emit(f'arm_lag{m}',k+m-1)
    elif t==1:
        off=np.linalg.norm(w[:,0,:2]-w[0,0,:2],axis=1)
        k=first(off[:c[0]+1 if c[0]is not None else 100]>.020)
        emit('shift',k)
        if c[0]is not None and c[0]+40<n and z[c[0]:c[0]+41,0].max()<.033:
            emit('low_after_grip',c[0]+40)
            if k is not None:emit('shift_then_low',c[0]+40)
    elif t in [2,3]:
        hands=[int(w[0,0,0]>0)] if t==2 else [int(w[0,i,0]>0)for i in (0,1)]
        for i,arm in enumerate(hands):
            k=c[arm]
            if k is None:continue
            h=26+arm*7
            gap=np.linalg.norm(w[:,i]-s[:,h:h+3],axis=1)
            lost=first((gap[k:k+41]>.12)&(q[k:k+41,6+arm*7]<.5))
            if lost is not None:emit('lost'+str(i),k+lost)
        if t==2:
            k=c[1-hands[0]]
            if k is not None and np.abs(w[k,0]-w[k,1]).sum()>=.15:emit('outside_at_handle',k)
    elif t==4:
        both=(q[:,6]<.5)&(q[:,13]<.5)
        i=first(both)
        if i is not None and i+40<n and np.any(z[i+40,:2]<.033):emit('one_low',i+40)
        held=both&(z[:,:2]>.033).all(1)
        for window in (40,80,120):
            if n>=window:
                k=first(np.convolve(held.astype(int),np.ones(window),mode='valid')==window)
                if k is not None:emit(f'dual_hold{window}',k+window-1)
    return alerts
if __name__=='__main__':
    from cohort187 import *
    rows=read(D/'cohort.json')['rows']
    for r in rows:
        t,s=r['t'],r['seed'];dd=path(t,s)
        with np.load(dd/'tape.npz')as z:
            w=z['world'];q=z['states']
        r['alarms']=signals(t,w,q)
        for name,i in r['alarms'].items():assert signals(t,w[:i+1],q[:i+1])[name]==i
        decisions=list(map(json.loads,(dd/'reaction.jsonl').read_text().splitlines()))
        r['interventions']=[dict(start=d['start'],goals=[g['role']for g in d.get('first',{}).get('goals',[])],accepted=d.get('accepted'),
                                   result=d.get('outcome'),reason=d.get('decision',{}).get('reason'))for d in decisions]
        if r['stable']:continue
        k=key(t,s)
        control=read(D/'control'/(k+'.json'));res=read(D/'candidate'/(k+'.json'))
        trials=read(D/'trials'/(k+'.json'))
        r['pair']=dict(key=k,passed=control['ok'],stable=control['ok']and control['stable'],accepted=res['stable'] and res['success'],
               mode=res['mode'],teacher=res['teacher'],cut=res['cut'],length=res['n'],original_drift_mm=round(1000*res['original_error'],3),
               trials=len(trials['trials']),starts=len(res['starts']))
    sums=[]
    for t in range(5):
        batch=[r for r in rows if r['t']==t]
        alarms=sorted({k for r in batch for k in r['alarms']})
        qualified=[r for r in batch if 'pair'in r]
        summary=dict(task=t,failures=sum(not r['reactive']for r in batch),unstable=sum(r['reactive']and not r['stable']for r in batch),
                paired=len(qualified),paired_base=sum(r['pair']['stable']for r in qualified),paired_repair=sum(r['pair']['accepted'] for r in qualified),
                frames=sum(r['pair']['length'] for r in qualified),starts=sum(r['pair']['starts'] for r in qualified),
                trials=sum(r['pair']['trials']for r in qualified),alarms={name:[sum(name in r['alarms']for r in batch if r['reactive']==k)for k in (False,True)]for name in alarms},
                accepted=[sum(any(d['accepted'] for d in r['interventions'])for r in batch if r['reactive']==k)for k in (False,True)])
        sums.append(summary)
        print(summary)
    save(D/'signals.json',dict(summary=sums,rows=rows))
