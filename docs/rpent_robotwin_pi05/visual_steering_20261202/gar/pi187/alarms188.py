"""Apply the existing prefix-only flags to three aligned policies. Keep live and privileged inputs separate."""
import json,sys
from pathlib import Path
import numpy as np
W=Path(__file__).resolve().parent
H=W.parents[1]/'handoff182'
O=H/'astra187/v2/serial187'
M=H/'pi187/mid50'
sys.path.insert(0,str(W.parent/'recover187'))
from failuremap186 import diagnose
read=lambda f:json.loads(f.read_bytes())

CORE=[('left_tracking_lag',),('empty_after_grip',),('lost_can','outside_at_handle'),
      ('lost_can','box_up'),('one_low',)]
EXTRA=[(),('left_separated','right_separated'),(),('can2_separated',),()]
def earliest(t,result,extra=True):
    return min([(i,k) for mode,keys in [('trigger',CORE[t]),('trial',EXTRA[t] if extra else ())]
                for k,i in result[mode].items() if k in keys],default=None)
def flags(path,t):
    with np.load(path) as f:return prefix(f['states'],f['world'],t)
def prefix(q,y,t):
    # Only send the task-specific observations to the model. Ground truth is for the privileged evaluator.
    physics,stage=diagnose(t,y,q)
    n=len(q)-1
    # Joint error known to the robot, no simulator object coordinates.
    lag=[]
    for hand in (0,1):
        j=7*hand;k=14+6*hand
        error=np.linalg.norm(q[:,j:j+6]-q[:,k:k+6],axis=1)
        hits=np.flatnonzero(np.convolve((error>.20).astype(int),np.ones(10),'valid')==10)
        if len(hits)and n>=10:lag.append(int(hits[0])+9)
    event=physics['flags']
    if lag:event=dict(event,arm_lag=min(lag))
    trial={}
    def first(mask):
        a=np.flatnonzero(mask)
        return int(a[0]) if len(a) else None
    def separated(side,index,beg,end):
        if beg>=end:return
        pos=q[beg:end,26+side*7:29+side*7]
        diff=np.linalg.norm(pos-y[beg:end,index],axis=1)
        when=first((q[beg:end,6+side*7]<.5)&(diff>.12))
        if when is not None:return beg+when
    # Same thresholds as the historical first-object flags. Never use the verdict or future samples.
    if t==3:
        for obj in [0,1]:
            side=int(y[0,obj,0]>0)
            i=first(q[:,6+side*7]<.5)
            if i is None:continue
            j=separated(side,obj,i,min(i+41,n+1))
            if j is not None:trial[f'can{obj+1}_separated']=j
            if i+40<=n and np.max(y[i:i+41,obj,2])-y[0,obj,2]<.033:trial[f'can{obj+1}_low']=i+40
    if t in (0,1):
        i=first(q[:,6]<.5)
        if i is not None:
            j=first(q[i:,6]>=.5)
            k=n+1 if j is None else i+j
            a=separated(0,0,i,k)
            if a is not None:trial['left_separated']=a
            if t==1 and k<=n:
                if q[k,13]>=.5:trial['both_open']=k
                end=first(q[k:,13]>=.5)
                a=separated(1,0,k,n+1 if end is None else k+end)
                if a is not None:trial['right_separated']=a
    return dict(trigger=event,trial=trial,steps=n)
def run():
    case=[]
    for t,s,p,f,a,*_ in read(M/'paired-report.json')['rows']:
        for method,win,file in [('gar',p,M/f'autonomous/{t}/5/{s}/tape.npz'),
                ('function',f,M/f'reaction/{t}/5/{s}/tape.npz'),
                ('astra',a,O/f'ten-mid-gar187-five-50000/{t}-{s}-pi/executed.npz')]:
            case.append(dict(policy=method,t=t,s=s,success=bool(win),**flags(file,t)))
    assert len(case)==720
    if len(sys.argv)>1:
        panel=O/'contact188-6-18'
        case=[]
        for k in read(panel/'keys.json'):
            d=panel/k
            if not (d/'result.json').is_file():continue
            r=read(d/'result.json')
            a=flags(d/'executed.npz',r['t'])
            u=earliest(r['t'],a)
            if u:
                with np.load(d/'executed.npz') as f:
                    first=prefix(f['states'][:u[0]+1],f['world'][:u[0]+1],r['t'])
                    assert earliest(r['t'],first)==u
            case.append(dict(t=r['t'],s=r['seed'],success=r['success'],alarm=u,**a))
        assert len(case)==32
        (W/'alarm32.json').write_text(json.dumps(case))
        print(len(case))
        return
    (W/'alarms188.json').write_text(json.dumps(case))
    print(len(case))
if __name__=='__main__':run()
