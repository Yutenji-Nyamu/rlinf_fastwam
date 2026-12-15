"""Capacity replication and independent first-input replay. Solver and control data stay fixed."""
import concurrent.futures as cf
import os, sys, time, importlib, traceback
from pathlib import Path
from sim_width65 import wave, s, HERE

def job(name, f, *args):
    print(time.ctime(),'start',name,flush=True)
    try:
        f(*args)
        print(time.ctime(),'finished',name,flush=True)
    except Exception:
        print(time.ctime(),'error',name,flush=True)
        traceback.print_exc()

def actor(root):
    env=s.environment(6)
    env.update(SIM_TWIN_TASK="put_object_cabinet")
    env['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
    s.bound([s.setting('--pi05-python'),'-Bu',HERE/'sim_policy66.py',root,'TG128'],env,s.B/'rpent',root/'policy.log',1450,6)

def optional(root,module):
    if (HERE/(module+'.py')).exists():
        importlib.import_module(module).run(root)

def run(root):
    with cf.ThreadPoolExecutor(3) as pool:
        tasks=[pool.submit(job,'TG128',wave,root,'TG',16,'TG128'),pool.submit(job,'DE56',wave,root,'DE',7,'DE56'),pool.submit(job,'actor',actor,root)]
        for f in tasks:f.result()
        jobs=[pool.submit(job,'DG96',wave,root,'DG',6,'DG96'),pool.submit(job,'twin',optional,root,'sim_twin66')]
        for f in jobs:f.result()
        job('policy',optional,root,'sim_compare66')

if __name__=='__main__':run(Path(sys.argv[1]))
