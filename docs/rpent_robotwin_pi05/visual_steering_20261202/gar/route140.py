"""State-conditioned clock and candidate generator. No score or rollout id in decisions."""
from pathlib import Path
import json
from collections import Counter

import numpy as np

from sense139 import facts, signature, marks, raw_events, ROLES, observations
from route140_retry import relocate, track_yaw

OFFSET={r:(7 if r in ('align','pull','front') else 13 if r.startswith('grab_')
           else 6 if '_' in r else 0) for r in ROLES}
JAWS=dict(close_start=1.,close_end=0.,grab_start=1.,grab_end=0.,release_start=0.,release_end=1.)
HANDLE={'align','pull','front','grab_start','grab_end'}


def pack(phase,budget,events):
    """Same slot, role, offset and priority as planner119.select."""
    if budget not in range(5):
        raise ValueError('budget')
    goals=[]
    for t,name,v in sorted(events,key=lambda a:ROLES.index(a[1])):
        if v is None or not (1<=t<=50):
            continue
        values=np.atleast_1d(np.asarray(v,dtype=float))
        if values.shape!=(1 if name in JAWS else 6,) or not np.isfinite(values).all():
            raise ValueError(name)
        goals.append(dict(slot=int(t),role=name,offset=OFFSET[name],values=values.tolist()))
    return dict(phase=phase,budget=budget,available=len(goals),goals=goals[:budget])


class Clock:
    """A vote from the nearest state of each reference, never query a future observation."""
    def __init__(self,trajectories):
        records=[]
        for q,w,spans in trajectories:
            t=marks(spans)
            records.append((signature(q,w),np.r_[t,raw_events(q,w)]))
        self.ticks=np.asarray([v for _,v in records])
        self.lengths=np.array([len(q) for q,_ in records])
        self.anchor={r:float(100*np.median(self.ticks[:,i]/self.ticks[:,ROLES.index('release_end')]))
                     for i,r in enumerate(ROLES)}
        self.x=np.stack([np.pad(q,((0,max(self.lengths)-len(q)),(0,0))) for q,_ in records])
        assert len(records)>=5

    def estimate(self,x,weight=1.,*,start):
        """Dense per-state estimate. Matrix evaluation is equivalent to separate one-row queries."""
        a,b=self.x,x
        if weight!=1.:
            a,b=a.copy(),b.copy()
            a[:,:,24:]*=weight
            b[:,24:]*=weight
        n,m,d=a.shape
        a=a.reshape(-1,d)
        distances=(a*a).sum(1)-2*(b@a.T)
        distances=distances.reshape(len(b),n,m)
        distances[:,np.arange(m)>=self.lengths[:,None]]=np.inf
        if start==0:
            # An initial pose can remain static for several expert steps. The clock starts at reset.
            distances[0,:,1:]=np.inf
        choices=np.argsort(distances.min(2),axis=1)[:,:5]
        match=np.take_along_axis(distances.argmin(2),choices,axis=1)
        ticks=self.ticks[choices]
        delta=np.rint(np.median(ticks-match[:,:,None],axis=1)).astype(int)
        fraction=np.median(match/ticks[:,:,ROLES.index('release_end')],axis=1)
        return 100*np.clip(fraction,0,1),delta

    def current(self,q,w):
        if len(q)!=len(w) or not len(q):
            raise ValueError('one observation and one command per time including reset')
        value,pred=self.estimate(signature(q,w)[-1:],start=len(w)-1)
        return (0. if len(w)==1 else float(value[0])),pred[0,:len(ROLES)]


def status(w):
    """Run each step. A near-empty jaw at the center is ambiguous until the object moves."""
    s=facts(w)
    a=w[-1]
    closed=len(w)>=4 and np.all(w[-4:,12]<.2)
    opened=np.any(s['travel']>=.125)
    if not opened and closed and s['dist'][-1]>.05:
        return 'edge_grip' if s['held'][-1] else 'miss'
    if (opened and s['goal'][-1]>.05 and np.linalg.norm(s['offset'][-1])>.10
            and not s['held'][-4:].any()):
        return 'slip'
    if opened and s['travel'][-1]<.075:
        return 'reclose'
    if opened and a[12]>.05 and s['held'][-2:].all() and np.all(s['goal'][-2:]>.06):
        return 'wide'
    if (opened and len(w)>=20 and np.all(w[-20:,12]>.85) and np.all(w[-20:,2]-w[-20:,5]>.10)
            and np.all(np.linalg.norm(s['offset'][-20:],axis=1)<.05)):
        return 'jam'
    return 'normal'


def propose(delta,w,budget,resolve,*,alarm=None):
    """resolve(role) reads fresh anchors, not a stale past goal. Retry motion starts with unloading."""
    if budget==0:
        return pack('free',0,[])
    observed=status(w)
    mode=observed if alarm is None or observed!='normal' else alarm
    a=w[-1]
    if mode in ('miss','edge_grip','slip'):
        # reset_grasp then relocate must be called from the post-retreat observation.
        return pack('reacquire',budget,[(12,'close_start',1.)])
    if mode in ('reclose','empty_pull'):
        return pack('reopen',budget,[(12,'grab_start',1.),(26,'front',resolve('front')),
                                     (38,'align',resolve('align'))])
    if mode in ('jam','high','wide'):
        return pack('realign',budget,[(36,'place',resolve('place'))])
    if mode=='open_now':
        if not (a[17]==3 and w[0,4]-a[4]>=.125 and np.max(abs(a[:2]-a[3:5]))<=.025
                and .007<a[2]-a[5]<.12):
            return pack('inspect',budget,[])
        return pack('release',budget,[(1,'release_end',1.)])
    events=[]
    for role,t in zip(ROLES,delta):
        if not 1<=t<=50:
            continue
        if role in HANDLE and (a[13]<.5 and role in ('front','align','grab_start')):
            continue
        if role in ('place','release_start') and a[12]>.05:
            continue
        if role in ('lift','place','release_start','release_end'):
            if w[0,4]-a[4]<.125 or a[17]!=3:
                continue
        value=JAWS[role] if role in JAWS else resolve(role)
        if value is not None:
            events.append((t,role,value))
    return pack('continue',budget,events)


def plan(clock,q,w,budget,resolve,alarm=None):
    """All rows through the current observation, including the reset."""
    progress,delta=clock.current(q,w)
    result=propose(delta,w,budget,resolve,alarm=alarm)
    cap={'reacquire':'approach','reopen':'front','realign':'lift'}
    valid=min(progress,clock.anchor[cap[result['phase']]]) if result['phase'] in cap else progress
    result.update(matched_pct=round(progress,2),progress_pct=round(valid,2))
    return result


def reobserve(arm,current,tcp,obj,height,budget,*,pick_rotation,old_quat,new_quat):
    """Call after the 12-step open and 12-step clearance, reading the new object pose."""
    adjusted,_,_=track_yaw(tcp,pick_rotation,old_quat,new_quat)
    fresh=relocate(arm,current,adjusted,obj,height)
    return pack('grasp' if fresh else 'new_view',budget,fresh or [])


def evaluate(p):
    g=Path(__file__).parent
    z=np.load(p/'track137.npz')
    meta=json.loads(str(z['meta']))
    contacts=json.loads((p/'contacts139.json').read_bytes())
    teachers=np.load(p/'teacher139.npz')
    raw=np.load(p/'raw139.npz')
    labels=json.loads((g/'label114.json').read_bytes())['events']
    pairs=json.loads((g/'paired136.json').read_bytes())['rows']
    seed={r['episode']:r['seed'] for r in pairs}
    examples={}
    detected={}
    refs={}
    for k in sorted(teachers.files,key=int):
        ss=teachers[k].astype(float)
        refs[seed[int(k)]]=(z['e'+k][:len(ss)].astype(float),ss,labels[int(k)]['spans'])
    errors={}
    totals=Counter(rejected_success=0,ever_flagged_success=0)
    for k,track in contacts.items():
        v=meta[k]
        q,w=observations(v,z[k],track)
        q[1:,6]=raw[k][:len(q)-1]
        same=int(k.split('_')[0])
        clock=Clock([rec for ix,rec in refs.items() if ix!=same])
        x=signature(q,w)
        truth=raw_events(q,w)
        for weight in (0.,.5,1.):
            progress,pred=clock.estimate(x,weight,start=0)
            for col,(t,y) in enumerate(zip((100,150,200),truth)):
                if y>t:
                    errors.setdefault((weight,col),[]).append(abs(t+pred[t,col-3]-y))
        totals['observations']+=len(w)-1
        signal=facts(w)
        # Vectorized search for the first actual invalid handoff before opening.
        closed=np.convolve((w[:,12]<.2).astype(int),np.ones(4,dtype=int))[:len(w)]==4
        invalid=closed & (signal['dist']>.05)&(np.maximum.accumulate(signal['travel'])<.125)
        if invalid.any():
            at=int(np.argmax(invalid))
            tag=status(w[:at+1])
            assert tag in ('edge_grip','miss')
            totals['ever_flagged_success' if v['win'] else 'ever_flagged_failure']+=1
        else:at=None
        # Test the schedule only. No recorded target or action past t=100 enters plan.
        request=plan(clock,q[:101],w[:101],4,lambda role:np.zeros(6))
        for item in request['goals']:
            del item['values']
        assert abs(request['matched_pct']-progress[100])<.01
        old=any(role=='align' and 100<t<=150 for t,role,_ in v['goals'])
        new=any(row['role']=='align' for row in request['goals'])
        if request['phase']=='reacquire':
            assert not new
            totals['rejected_success' if v['win'] else 'rejected_failure']+=1
            detected[k]=[at,status(w[:101]),round(float(progress[100]),1),int(w[100,17])]
        if old and v['win']:
            totals['old_align_success']+=1
            totals['new_align_success']+=int(new)
        if k in ('553_4','514_4','0_4','1873_4','223_4','1519_0'):
            examples[k]=dict(matched_t0_to_250_by25=[0.]+progress[25:251:25].round(1).tolist(),
                             next_at100=request,first_invalid=at)
    timing={}
    for weight in (0.,.5,1.):
        timing[weight]=[dict(count=len(errors[weight,j]),mae=round(float(np.mean(errors[weight,j])),3))
                        for j in range(3)]
    return dict(references=len(refs),trials=len(contacts),counts=dict(totals),
                timing_fields=['right_close','drawer_125mm','left_release'],timing=timing,
                detections=detected,examples=examples)


if __name__=='__main__':
    import sys
    print(json.dumps(evaluate(Path(sys.argv[1])),indent=1))
