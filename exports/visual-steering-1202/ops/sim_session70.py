"""Bounded replay in a clean copy of the performance template."""
from sim_width65 import s,HERE,wave
import sys, os, traceback, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from sim_initial70 import install

def five(root):
    env=s.environment(5)
    env.update(SIM_BENCH_TRACE='1',SIM_REPLAY_SHARD='0',SIM_TWIN_TASK='put_object_cabinet')
    env['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
    box=root/'TE/case'
    box.mkdir(parents=True)
    s.bound([s.AP,'-Bu',HERE/'sim_trial_twin.py','TE',box,'pool'],env,s.B/'rpent',box/'run.log',440,5)
    s.save(root/'te.json',s.compare('TE',root.parent/'accel60/TE/repeat/0/case',box))

def actor(root):
    env=s.environment(5)
    env.update(SIM_TWIN_TASK='put_object_cabinet')
    env['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
    s.bound([s.setting('--pi05-python'),'-Bu',HERE/'sim_twin_rt.py','predict',root/'test'],env,s.B/'rpent',root/'predict.log',220,5)

def job(fn,*a):
    print(time.ctime(),fn.__name__,flush=True)
    try:
        fn(*a)
    except Exception:
        traceback.print_exc()

def left(root):
    job(five,root)
    job(actor,root)

if __name__=='__main__':
    root=Path(sys.argv[1])
    install(HERE)
    with ThreadPoolExecutor(2)as pool:
        tasks=[pool.submit(left,root),pool.submit(job,wave,root,'TG',4,'tg32')]
        for t in tasks:t.result()
