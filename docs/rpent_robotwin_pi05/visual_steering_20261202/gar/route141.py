"""Causal policy bridge. t counts completed commands, next action is t+1."""
import numpy as np
from cabinet_route112 import classify, pull_alert
from sense139 import facts

def screen(history,proposal,q):
    """history includes reset and now. proposal contains CPU states for q, not the real future."""
    t=len(history)-1
    if not 0<len(proposal)<=50 or proposal.shape[1]!=19 or len(proposal)!=len(q):
        raise ValueError("preview length")
    w=np.vstack((history,proposal))
    s=facts(w)
    at=lambda name,i: dict(reason=name,first=t,cut=int(i))
    travel,xy,held=s['travel'],s['goal'],s['held']
    if t<100 and not np.any(travel[:t+1]>=.125):
        cut,kind=classify(w[:,:3],w[1:,17],w[1:,12],t)
        if kind:
            i=np.flatnonzero(np.linalg.norm(w[:,:2]-w[0,:2],axis=1)>=.06)[0]
            return at(kind,max(t,min(cut,i-4)))
    seen=np.maximum.accumulate(travel)>=.125
    if not seen[t]:
        if s['dist'][-1]>.05 and not (held[-1] and s['lift'][-1]>.025) and np.max(w[-4:,12])<.2 and not seen[-1]:
            return at('empty_grip',len(w)-1)
        close=np.flatnonzero(w[:,13]<.1)
        if len(close):
            j=close[0]
            for i in range(max(t,j),len(w)):
                a=w[i]
                state=dict(left_gripper=a[12],right_gripper=a[13],right_tcp_pose=a[9:12])
                if pull_alert(w[0,4],seen[i],a[:6].reshape(2,3),state,a[17:19],w[j,10]):
                    return at('empty_pull',i)
    if not seen[-1]:return
    ready=held & (travel>=.125) & (s['lift']>.08)&(w[:,12]<.5)
    ready[:t]=False
    start=int(np.argmax(ready)) if ready.any() else t
    if np.any(seen[t:]&(travel[t:]<.075)) and xy[-1]>.05:
        return at('reclose',start)
    jaw=q[:,6]
    height=w[:,2]-w[:,5]
    gap=np.linalg.norm(s['offset'],axis=1)
    if xy[-1]>.05 and np.any((gap[t+1:]>.10)&(jaw<.20)&(xy[t+1:]>.05)):
        return at('slip',start)
    # A stalled sideways transfer which still descends is pressing into the rim.
    r=w[-10:,:3]-w[-10:,3:6]
    if (len(proposal)>=10 and np.max(r[:,0])<-.10 and np.ptp(r[:,0])<.015
            and np.min(r[:,2])>.11 and r[0,2]-r[-1,2]>.005 and held[-1]):
        return at('rim',start)
    opening=np.flatnonzero(jaw>.05)
    wide=np.flatnonzero(jaw>.30)
    if len(wide) and xy[t+wide[0]]>.06:
        return at('wide',start)
    if len(opening):
        i=t+int(opening[0])
        if xy[i]<=.025 and height[i]>.20 and len(wide):return at('high',start)
        if xy[-1]>.05 and xy[i]<=.05:
            if height[i]>.12:return at('high',start)
            if xy[i]<=.025 and .007<height[i]<.12 and held[i]:return at('ejection',i)
            return at('release_bias',start)
    if len(jaw)>=20 and np.min(jaw[-20:])>.85 and np.max(gap[-20:])<.05 and np.min(height[-20:])>.1:
        return at('jam',start)

ROUTE=dict(fall='prevent', sweep='prevent', empty_grip='regrasp', empty_pull='reopen',
           reclose='reopen', wide='place', rim='place', slip='place', high='place', jam='place',
           ejection='release', release_bias='place')

def decide(clock,q,w,proposed,preview):
    """preview returns CPU observations of this proposal, excluding the initial observation.
    A ticket authorizes at most the indicated prefix. Never reuse the rest after intervention.
    """
    if len(q)!=len(w) or not len(q) or not 1<=len(proposed)<=50:
        raise ValueError('length')
    simulated=preview(proposed.copy())
    if len(simulated)>len(proposed):raise ValueError("preview outside proposal")
    alarm=screen(w,simulated,proposed[:len(simulated)])
    normal,_=clock.current(q,w)
    if not alarm:
        return dict(route='continue',cut=len(w)-1+len(simulated),normal_pct=round(normal,2))
    route=ROUTE[alarm['reason']]
    phase=dict(prevent='approach',regrasp='approach',reopen='front',place='lift',release='release_start')
    return dict(**alarm,route=route,normal_pct=round(normal,2),
                resume_pct=round(min(normal,clock.anchor[phase[route]]),2))

def local(route,obs,origin):
    """Within a recovery the next unmet physical goal takes precedence over nominal time."""
    obj,drawer=obs['xyz']
    held=obs['contacts'][0,0]==3
    opening=obs['grip'][0]
    raised=obj[2]-origin[0,2]
    travel=origin[1,1]-drawer[1]
    delta=obj-drawer
    error=np.max(np.abs(delta[:2]))
    if route in ('prevent','regrasp'):
        if not held or opening>.50:return 'retry'
        if raised<.08:return 'lift'
    if travel<.125:return 'pull'
    if not held:return 'inspect'
    if route=='release' and error<=.025 and .007<delta[2]<.12:return 'release'
    if raised<.08:return 'lift'
    if error>.025:return 'center'
    if .007<delta[2]<.12:return 'release'
    return 'lower'

def permit(probe):
    """No outcome, score or identifier enters this test. Refuse a jammed or unreachable alternative."""
    if probe.get('jam'):
        return 'jam'
    if probe.get('stop'):
        return 'no_path'
    if probe.get('opened',0) is None and probe.get('contact')==3:
        return 'blocked'
    return 'usable'

def choose(ticket,simulate):
    """simulate(ticket,axis,tilt) probes the fixed controller on a CPU copy at the proposed cut.
    Never rank candidates by their final score or replay commands from a later model call.
    """
    action=dict(ticket)
    if ticket['route']=='continue':return action
    probe=simulate(ticket,'x',False)
    axis='x'
    if ticket['route'] in ('prevent','regrasp') and probe.get('stop') in ('lift','relocate'):
        axis='y'
        probe=simulate(ticket,axis,False)
    if permit(probe) in ('jam','blocked'):
        action['tilt']=True
        probe=simulate(ticket,axis,True)
    if (permit(probe)=='jam' and axis=='x' and ticket['route'] in ('prevent','regrasp')):
        axis='y'
        action['tilt']=False
        probe=simulate(ticket,axis,False)
    decision=permit(probe)
    if decision!='usable':
        return dict(ticket,route='review',blocked_route=ticket['route'],veto=decision)
    if ticket['route'] in ('prevent','regrasp'): action['axis']=axis
    return action

def online(clock,q,w,proposed,preview,simulate):
    """One transaction. Continue normally, hold for re-observation, or execute to cut and recover.
    Call recover(...,ticket,cal,proposed,ticket.get('axis','x'),ticket.get('tilt',False)) only after a committed handoff.
    """
    ticket=decide(clock,q,w,proposed,preview)
    return choose(ticket,simulate)
