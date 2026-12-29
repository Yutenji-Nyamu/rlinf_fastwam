"""Scope optimization to one synchronous RoboTwin EE call after warmup.
The two optimizers keep separate state. Skip JS reset only if the private
planner has distinct MPPI and rollout state, and while using plan_single.
"""
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch
from collections import Counter
import active186
stats=Counter()

def prepare():
    from curobo.opt.particle import parallel_mppi as m
    old=m.SampleLib
    try:
        active186.enable()
        return m.SampleLib
    finally:
        m.SampleLib=old

@lru_cache(1)
def sample_factory():
    return prepare()

def different(mg):
    ee=mg.trajopt_solver.solver
    js=mg.js_trajopt_solver.solver
    if ee is js or ee.safety_rollout is js.safety_rollout:return False
    for a in ee.optimizers:
        for b in js.optimizers:
            if a is b:return False
            if hasattr(a,'_sample_set') and hasattr(b,'_sample_set'):
                if a._sample_set.data_ptr()==b._sample_set.data_ptr():return False
                if a._sample_iter.data_ptr()==b._sample_iter.data_ptr():return False
                if a.mean_lib.halton_generator._int_gen is b.mean_lib.halton_generator._int_gen:return False
    return True

@contextmanager
def changes(mg):
    from curobo.opt.particle import parallel_mppi as m
    js=mg.js_trajopt_solver
    orig_js=js.reset_seed
    orig_reset=mg.reset_seed
    orig_jsplan=mg._plan_js_from_solve_state
    def deferred():
        mg._waiting186=True
        stats['deferred']+=1
    def catch(*a,**k):
        if getattr(mg,'_waiting186',False):
            orig_js()
            mg._waiting186=False
            stats['caught']+=1
        return orig_jsplan(*a,**k)
    def new_reset():
        with patch.object(js,'reset_seed',deferred),patch.object(m,'SampleLib',sample_factory()):
            return orig_reset()
    with patch.object(mg,'reset_seed',new_reset),patch.object(mg,'_plan_js_from_solve_state',catch):
        yield

def bind(task):
    robot=task.robot
    if getattr(robot,'communication_flag',True):return
    def one(side):
        name=side+'_plan_path'
        old=getattr(robot,name)
        if getattr(old,'_ee_only186',False):return
        def solve(*a,**k):
            planner=getattr(robot,side+'_planner')
            mg=getattr(planner,'motion_gen',None)
            if mg is None or not hasattr(mg,'_plan_js_from_solve_state') or not different(mg):
                stats['original']+=1
                return old(*a,**k)
            with changes(mg):
                return old(*a,**k)
        solve._ee_only186=True
        setattr(robot,name,solve)
    for side in ('left','right'):one(side)
