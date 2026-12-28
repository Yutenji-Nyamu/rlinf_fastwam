"""Pre-registered physical signals, assessed on both successful and failed 180k rollouts."""
from rebuild import *

def signals(t,a,q,w):
    obs={}
    def first(key,mask,offset=0):
        at=np.flatnonzero(mask)
        if len(at):obs[key]=int(at[0])+offset
    dz=w[:,:2,2]-w[0,:2,2]
    if t==1:
        # Object starts upright, the first contact should preserve its base.
        close=np.flatnonzero(q[:,6]<.50)
        end=int(close[0]) if len(close) else min(100,len(q)-1)
        shift=np.linalg.norm(w[:end+1,0,:2]-w[0,0,:2],axis=1)
        first('pushed_before_grip',shift>.020)
        if len(close)and end+40<len(w) and max(dz[end:end+41,0])<.033:
            obs['empty_after_grip']=end+40
    if t==2:
        # At the first real rise of the basket, has the can remained close?
        delta=np.abs(w[:,0]-w[:,1]).sum(1)
        rise=np.flatnonzero(dz[:,1]>.02)
        if len(rise):
            j=int(rise[0])
            if delta[j]>=.15:obs['outside_at_lift']=j
        # Do not require the can to lift at handover. Check whether it is close
        # to the basket by the time the other gripper tries to lift the handle.
        k=13 if w[0,0,0]<0 else 6
        close=np.flatnonzero(q[:,k]<.50)
        if len(close):
            j=int(close[0])
            if delta[j]>=.15:obs['outside_at_handle']=j
    if t==4:
        close=np.flatnonzero((q[:,6]<.5)&(q[:,13]<.5))
        if len(close):
            j=int(close[0])+40
            if j<len(q) and (dz[j,:2]<.033).any():obs['one_low']=j
    return obs

def main():
    report={}
    for t in (1,2,4):
        table=[]
        for s in bank(t)['seeds']:
            a,q,w=tape(t,s)
            hit=signals(t,a,q,w)
            r=read(folder(t,s)/'result.json')
            table.append(dict(seed=s,success=r['success'],hit=hit,n=r['steps']))
        keys=sorted(set(k for r in table for k in r['hit']))
        rates={}
        for key in keys+['either']:
            called=[r for r in table if (key=='either'and r['hit'])or key in r['hit']]
            rates[key]=dict(flags=len(called),fail=sum(not r['success']for r in called),success=sum(r['success']for r in called),
                            median_step=float(np.median([min(r['hit'].values())if key=='either'else r['hit'][key]for r in called])))
        report[t]=dict(n=len(table),fail=sum(not r['success']for r in table),metrics=rates,flagged=[r for r in table if r['hit']])
        print(t,rates)
    write(OUT/'signals.json',report)
if __name__=='__main__':main()
