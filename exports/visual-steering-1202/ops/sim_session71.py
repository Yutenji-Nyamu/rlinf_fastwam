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

def views(root):
    plan=s.read(s.FORMAL/'plan.json')
    src=Path(plan['training_source'])
    e={**os.environ,**s.read(s.FORMAL/'training-environment.json')}
    e.update(CUDA_VISIBLE_DEVICES=s.read(s.FORMAL/'native-g6.json')['device_view']['uuid'],
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONPATH=os.pathsep.join([str(src),e.get('PYTHONPATH','')]))
    s.bound([plan['python'],'-uB',HERE/'sim_controls71.py',s.FORMAL,root],e,src,root/'views.log',280,6)

def job(fn,*a):
    print(time.ctime(),fn.__name__,flush=True)
    try:
        fn(*a)
    except Exception:
        traceback.print_exc()

def right(root):
    job(wave,root,'TG',4,'tg32')
    job(views,root)

if __name__=='__main__':
    root=Path(sys.argv[1])
    from sim_pair71 import instrument
    install(HERE)
    instrument(HERE)
    with ThreadPoolExecutor(2)as pool:
        tasks=[pool.submit(job,f,root)for f in (five,right)]
        for t in tasks:t.result()
