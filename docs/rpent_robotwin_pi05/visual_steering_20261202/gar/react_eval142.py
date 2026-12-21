"""Attach a proposal-first evaluation. Only model predictions execute in the measured scene."""
from pathlib import Path
import json


def patch_source(text):
    def rewrite(before, after):
        nonlocal text
        if text.count(before)!=1:
            raise ValueError(before)
        text=text.replace(before,after)
    rewrite('self.gar119 = Planner(self)', 'from react_eval142 import Controller\n                self.gar119 = Controller(self)')
    rewrite('            receipt = result["gar_audit"]',
            '''            req,result,actions=self.gar119.consider(req,packed,result,actions)
            receipt = result["gar_audit"]''')
    rewrite('                if terminal or interrupted:',
            '''                if terminal or interrupted or self.gar119.stop(self.step):''')
    rewrite('        final,_=self.observe()', '        self.gar119.close()\n        final,_=self.observe()')
    compile(text,'reactive-episode','exec')
    return text


def plan_of(route, targets=(), available=None):
    goals=list(targets)
    assert len(goals)<=4
    if available is None:
        available=len(goals)
    assert available>=len(goals)
    return dict(channel=5,budget=4,phase=route,available=available,goals=goals)


class Controller:
    def __init__(self,ep,engine=None):
        if engine is None:
            from reactive142 import Reactive
            engine=Reactive(ep.task,ep.env,ep.sub,ep.seed)
        self.engine=engine
        self.ep=ep
        self.until=None
        self.ready=None
        self.begin=0

    def plan(self,observation,budget):
        assert budget==4
        self.begin=self.ep.step
        if self.until is not None:
            assert self.until==self.begin
            self.until=None
            self.ready=self.engine.takeover(budget=4)[0]
            return plan_of(self.ready["route"],self.ready["goals"],self.ready.get("available"))
        return plan_of("proposal")

    def consider(self,req,packed,result,actions):
        import numpy as np
        start=self.begin
        if self.ready is not None:
            decision=self.ready
            self.ready=None
            outcome='reobserved'
        else:
            decision=self.engine.plan(actions,budget=4)[0]
            outcome='autonomous'
            if decision['route'] not in ('continue','review'):
                cut=int(decision['cut'])
                assert start<=cut<=start+50
                if cut>start:
                    self.until=cut
                    outcome='prefix'
                elif decision.get('goals'):
                    # A second query at the same robot state uses exactly the same observation and noise.
                    np.save(self.ep.out/f'proposal-{start:04d}.npy',actions)
                    plan=plan_of(decision['route'],decision['goals'],decision.get('available'))
                    req=dict(req,gar=json.loads(json.dumps(plan,default=plain,allow_nan=False)))
                    packed['_collection_request']=req
                    result=self.ep.policy.predict(packed)
                    actions=np.asarray(result['action'])
                    if result['request']!=req or actions.shape!=(50,14) or not np.isfinite(actions).all():
                        raise RuntimeError('Invalid second model response')
                    outcome='regenerated'
        entry=dict(start=start,call=req['call'],seed=self.ep.seed,noise=req['noise_seed'],
                   outcome=outcome,stop=self.until,decision=decision)
        with (self.ep.out/'reaction.jsonl').open('a') as stream:
            stream.write(json.dumps(entry,default=plain,allow_nan=False)+'\n')
        return req,result,actions

    def record(self,state,action,xyz):
        self.engine.observe(action.astype(float))

    def stop(self,step):
        return self.until==step

    def close(self):
        self.engine.close()


def plain(value):
    return value.tolist()
