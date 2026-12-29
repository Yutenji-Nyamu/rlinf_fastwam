"""Measure the inactive joint-space branch of cuRobo 0.7.8.
Exercise the actual EE planner, compare RNG/rollout inputs and time the extra reset.
This is a stand-alone test, not a global change to cuRobo.
"""
import os,sys,inspect,json,time,random
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import eeprobe186 as ee

def verify(task,step,n,root,label,vals):
    import torch
    from curobo.wrap.reacher.motion_gen import MotionGen as MG
    from curobo.opt.particle.parallel_mppi import ParallelMPPI as MP
    results=[]
    calls=[]
    assert not task.robot.communication_flag
    def bind(mg,side,stack):
        js=mg.js_trajopt_solver
        ee_traj=mg.trajopt_solver
        assert js is not ee_traj and js.solver is not ee_traj.solver
        assert not set(id(x) for x in js.solver.optimizers).intersection(id(x) for x in ee_traj.solver.optimizers)
        active=[o for o in ee_traj.solver.optimizers if isinstance(o,MP)]
        assert active
        jmp=[o for o in js.solver.optimizers if isinstance(o,MP)]
        assert ee_traj.solver.safety_rollout is not js.solver.safety_rollout
        assert jmp
        for a in active:
            for b in jmp:
                assert a._sample_set.data_ptr()!=b._sample_set.data_ptr()
                assert a._sample_iter.data_ptr()!=b._sample_iter.data_ptr()
                assert a.mean_lib.halton_generator._int_gen is not b.mean_lib.halton_generator._int_gen
        def rng():
            return [torch.get_rng_state(),torch.cuda.get_rng_state()]+[o._sample_set.clone() for o in active]
        real=js.reset_seed
        reset=mg.reset_seed
        def timed():
            torch.cuda.synchronize()
            begin=time.monotonic()
            reset()
            torch.cuda.synchronize()
            results[-1]['reset_all']=time.monotonic()-begin-results[-1]['inspect']
        def measured():
            begin=time.monotonic()
            before=rng()
            r=random.getstate()
            j=np.random.get_state()
            torch.cuda.synchronize()
            at=time.monotonic()
            real()
            torch.cuda.synchronize()
            end=time.monotonic()
            ok=all(torch.equal(x,y) for x,y in zip(before,rng()))
            ok=ok and r==random.getstate() and all(np.array_equal(a,b) for a,b in zip(j,np.random.get_state()))
            assert ok
            torch.cuda.synchronize()
            results[-1].update(branch=end-at,inspect=at-begin+time.monotonic()-end,rng_equal=ok)
        def no_js(*args,**kw):raise RuntimeError('JS branch used')
        orig=mg.plan_single
        def single(*args,**kw):
            calls.append(side)
            return orig(*args,**kw)
        stack.enter_context(patch.object(js,'reset_seed',measured))
        stack.enter_context(patch.object(mg,'reset_seed',timed))
        stack.enter_context(patch.object(mg,'plan_single',single))
        stack.enter_context(patch.object(mg,'_plan_js_from_solve_state',no_js))
        orig_path=getattr(task.robot,side+'_plan_path')
        def clocked(*args,**kw):
            results.append(dict(side=side))
            t=time.monotonic()
            result=orig_path(*args,**kw)
            torch.cuda.synchronize()
            results[-1]['solve']=time.monotonic()-t-results[-1]['inspect']
            return result
        stack.enter_context(patch.object(task.robot,side+'_plan_path',clocked))
    with ExitStack() as stack:
        for side in ('left','right'):
            bind(getattr(task.robot,side+'_planner').motion_gen,side,stack)
        for i in range(3,n+3):
            step(i)
            if task.eval_success:break
    assert calls==[r['side'] for r in results]
    summary={k:sum(x[k] for x in results) for k in ('reset_all','branch','solve')}
    (root/(label+'.json')).write_text(json.dumps(dict(n=len(results),seconds=summary,rows=results)))
    print(len(results),summary,flush=True)
if __name__=='__main__':
    block=inspect.getsource(ee.run).split('    cp=cProfile.Profile()')[0]
    ctx=dict(vars(ee),verify=verify)
    exec(compile(block+'    verify(task,step,n,root,label,vals)\n','<measure-js>','exec'),ctx)
    ctx['run']()
    os._exit(0)
