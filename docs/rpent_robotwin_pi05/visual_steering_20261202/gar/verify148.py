"""Reactive candidate selection for GAR 48k. No target writeback, new noise, seed routing or policy update."""
from pathlib import Path
import json
import numpy as np
from react_eval142 import Controller as Previous,plan_of,plain

def early(history,states):
    """Only inspect an autonomous proposal. All indices count completed commands."""
    t=len(history)-1
    if not 80<=t<200 or history[0,4]-history[-1,4]>=.125:return
    left=history[-1]
    if np.max(history[:,2])-history[0,2]>.08:return
    drop=np.flatnonzero((states[:,2]<history[0,2]-.08)|
       (np.linalg.norm(np.diff(np.vstack((left[:3],states[:,:3])),axis=0),axis=1)>.10))
    if len(drop):
        return dict(reason='projected_flight',route='regrasp',cut=max(t,t+int(drop[0])+1-4),first=t)
    if np.mean(history[-5:,12])>.7 and left[2]-history[0,2]<.005 and left[17]==3:
        return dict(reason='open_under_contact',route='regrasp',cut=t,first=t)

def metrics(start,states,q):
    """Reject clear regressions by using physical geometry, never the archived success flag."""
    assert len(states)>0
    jaw=q[:len(states),6]
    xy=np.max(abs(states[:,:2]-states[:,3:5]),axis=1)
    gap=np.linalg.norm(states[:,:3]-states[:,6:9],axis=1)
    escape=(gap>.10)&(xy>.05)
    n=len(states)
    return dict(frames=n,first_open=round(float(jaw[0]),5),open12=round(float(jaw[min(11,n-1)]),5),
       retreat_mm=round(float((states[min(23,n-1),8]-start[8])*1000),2),
       distance_mm=round(float(xy[-1]*1000),2),separation_mm=round(float(np.max(gap)*1000),2),
       hit_slip=bool(escape.any()),over_lip=bool(np.any(xy<=.05)),near=bool(xy[-1]<=.05),
       crashed=bool(np.min(states[:,2]-start[2])<-.28 or np.max(gap)>.40))
def simulate(self,past,xyz,proposal):
    self.start(past,xyz)
    t=len(past)
    for a in proposal:
        self.ep.task.take_action(a.copy(),action_type='qpos')
        self.history.append(self.sample())
        if self.ep.task.eval_success:break
    r=np.array(self.history[t+1:])
    self.used=np.concatenate((past,proposal[:len(r)]))
    return metrics(self.history[t],r,proposal)
def verdict(route,base,alt=None):
    if alt is None:
        if route=='release' and base['first_open']>=.8 and base['near'] and not base['crashed']:
            return 'fresh_open'
        if route=='place' and base['near'] and not base['hit_slip']:return 'retain_centered'
        return 'compare'
    if alt['crashed']:return 'unsafe_path'
    if route in ('regrasp','prevent'):
        if alt['frames']<24 or alt['open12']<.8:return 'closed_on_exit'
        if alt['retreat_mm']<30:return 'no_retreat'
    elif route in ('place','release','reopen'):
        if alt['hit_slip']:return 'loss_of_grip'
        if route=='release' and alt['first_open']<.8:return 'slow_open'
        if route=='place' and not alt['over_lip'] and alt['distance_mm']>80:return 'missed_drawer'
        if base.get('near',False) and not alt['near']:return 'worse_endpoint'
    return 'accept'
def reduced(route,goals):
    roles={'place':('clear_lip','lower'),'regrasp':('clear_open',),'prevent':('clear_open',)}.get(route,())
    if len(goals)>1:
        for r in roles:
            g=next((g for g in goals if g['role']==r),None)
            if g:yield [g]

class Controller(Previous):
    def __init__(self,ep,engine=None):
        super().__init__(ep,engine)
        self.recheck=None
    def plan(self,observation,budget):
        super().plan(observation,budget)
        # An interrupted chunk always obtains a fresh, unmarked proposal first.
        return plan_of('proposal')
    def consider(self,req,packed,result,actions):
        t=self.begin
        route_info=self.ready
        self.ready=None
        decision=route_info if route_info is not None else self.engine.plan(actions,budget=4)[0]
        route=decision['route']
        cut=int(decision.get('cut',t))
        log=[];chosen=(req,result,actions)
        outcome='autonomous'
        mark=None
        def inspect(q):
            x=self.engine._query(np.asarray(q,dtype=float)[:700-t],inspect_only=True)
            if 'error' in x:raise RuntimeError(x['error']+': '+x.get('detail',''))
            return x
        def predict(goals):
            requested=plan_of(route,goals)
            alt=dict(req,gar=json.loads(json.dumps(requested,default=plain,allow_nan=False)))
            packed['_collection_request']=alt
            r=self.ep.policy.predict(packed)
            q=np.asarray(r['action'])
            if r['request']!=alt or q.shape!=(50,14) or not np.isfinite(q).all():raise ValueError('invalid prediction')
            return alt,r,q
        if self.recheck is not None and t>=self.recheck:
            # Physics is observed again at the next request; never infer a regrasp just from open fingers.
            actual=self.engine._query(np.asarray(actions[:1],float),inspect_only='observed')
            if 'error' in actual:raise RuntimeError(actual['error'])
            mark=actual;self.recheck=None
            if not actual['lifted'] and route in ('continue','review') and actual['on_table'] and 700-t>=50:
                decision=self.engine._query(np.asarray(actions,float),inspect_only='retry')
                if 'error' in decision:raise RuntimeError(decision['error'])
                decision=dict(decision['decision'],goals=decision['goals'])
                route=decision['route'];cut=decision['cut']
        if route not in ('continue','review'):
            assert t<=cut<=min(t+50,700)
            if cut>t:
                self.until=cut;outcome='prefix'
            elif decision.get('goals'):
                base=inspect(actions)
                choice=verdict(route,base)
                log.append(dict(mode='fresh' if route_info else 'original',metrics=base,why=choice))
                if choice=='compare':
                    np.save(self.ep.out/f'proposal-{t:04d}.npy',actions)
                    for i,goals in enumerate([decision['goals'],*reduced(route,decision['goals'])]):
                        cand=predict(goals)
                        alt=inspect(cand[-1])
                        why=verdict(route,base,alt)
                        np.save(self.ep.out/f'candidate-{t:04d}-{i}.npy',cand[-1])
                        log.append(dict(mode='guided',goals=goals,metrics=alt,why=why))
                        if why=='accept':
                            chosen=cand;outcome='regenerated'
                            if route in ('regrasp','prevent'):self.recheck=t+92
                            break
                    if outcome=='autonomous':outcome='rejected'
                else:outcome=choice
        packed['_collection_request']=chosen[0]
        entry=dict(start=t,call=req['call'],seed=self.ep.seed,noise=req['noise_seed'],stop=self.until,
            outcome=outcome,decision=decision,attempts=log,extra_calls=max(0,len(log)-1),executed_goals=chosen[0]['gar']['goals'],
            lift_check=mark)
        with (self.ep.out/'reaction.jsonl').open('a')as f:
            f.write(json.dumps(entry,default=plain,allow_nan=False)+'\n')
        return chosen
