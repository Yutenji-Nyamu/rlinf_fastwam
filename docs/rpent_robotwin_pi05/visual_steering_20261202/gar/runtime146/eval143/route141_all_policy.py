"""Unified candidate. Independent CPU forecasts only. Uses no case ids or archived outcomes."""
import numpy as np
from route141 import screen,choose,ROUTE
from route141_all_early import earlier,low_slip
from route141_all_push import strong_push,dropped


def need_hold(r):
    """Is there an incomplete release at the end of this 50-action proposal?"""
    if len(r)!=51:return False
    i=np.flatnonzero(r[1:,-1]>.05)
    if not len(i) or not .20<r[-1,-1]<.8:return False
    rel=r[:,:3]-r[:,3:6]
    xy=np.max(abs(rel[:,:2]),axis=1)
    far=np.linalg.norm(r[-1,:3]-r[-1,6:9])>.08
    moving=np.linalg.norm(rel[-1]-rel[-2])>.01
    return bool(xy[i[0]]<=.05 and ((far and moving) or xy[-1]>.05))


def route(history,proposal,preview,simulate):
    """history includes the reset. preview(q) returns projected 19D sensors and
    a callback that can issue a synthetic full-open command for 200 physics ticks
    on that copy and return the horizontal error in mm. simulate(ticket,axis,tilt)
    starts again at the unmodified prefix. Only geometry signals are consumed.
    """
    t=len(history)-1
    states,settle=preview(proposal.copy())
    if not 0<len(states)<=len(proposal)<=50:raise ValueError('one proposal required')
    q=proposal[:len(states)]
    window=np.vstack([history[-1],states])
    alarm=screen(history,states,q)
    if alarm:
        alarm['route']=ROUTE[alarm['reason']]
        alarm=low_slip(history[0],window,alarm) or alarm
    elif t==0 and len(states)==50:
        alarm=strong_push(history[0,:3],states[:,:3])
    elif len(states)==50 and np.any((window[:,2]-history[0,2]>.08)
                                              & (history[0,4]-window[:,4]>=.125) & (window[:,12]<.5)):
        r=np.c_[window[:,:14],np.r_[0.,q[:,6]]]
        mm=settle() if need_hold(r) else None
        alarm=earlier(history[0],r,mm,first=t)
    if not alarm:return dict(route='continue',cut=t+len(states))

    signals=[]
    def probe(ticket,axis,tilt):
        p=simulate(ticket,axis,tilt)
        signals.append({k:p[k] for k in ('stop','opened','jam','distance','contact') if k in p})
        return signals[-1]
    decision=choose(alarm,probe)
    if dropped(alarm,signals[-1]):
        retry=dict(alarm,reason='earlier_clear',cut=max(t,alarm['cut']-8))
        decision=choose(retry,probe)
    return decision
