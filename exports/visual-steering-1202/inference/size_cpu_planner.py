"""Run the original MPlib parameterizer in CPU-only workers using the actual joint limits."""
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import partial
import multiprocessing as mp
import os
from types import SimpleNamespace

STATS={'calls':0,'fallbacks':0}
WORKERS=set()

def init():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    from size_solver_cache import enable
    enable()

def parameterize(velocity,acceleration,path,step,verbose):
    from mplib.planner import Planner
    limits=SimpleNamespace(joint_vel_limits=velocity,joint_acc_limits=acceleration)
    return Planner.TOPP(limits,path,step,verbose),os.getpid()

def dispatch(pool,original,path,step=.1,verbose=False):
    target=original.__self__
    try:
        result,pid=pool.submit(parameterize,target.joint_vel_limits,target.joint_acc_limits,path,step,verbose).result()
    except (BrokenProcessPool,OSError):
        STATS['fallbacks']+=1
        return original(path,step,verbose)
    WORKERS.add(pid)
    STATS['calls']+=1
    return result

def attach(episodes,workers):
    pool=ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=init)
    for episode in episodes:
        for wrapper in (episode.task.robot.left_mplib_planner,episode.task.robot.right_mplib_planner):
            original=wrapper.TOPP
            target=original.__self__
            if not hasattr(target,'joint_vel_limits') or not hasattr(target,'joint_acc_limits'):
                raise ValueError("Sorting planner lacks native joint limits")
            wrapper.TOPP=partial(dispatch,pool,original)
    return pool
