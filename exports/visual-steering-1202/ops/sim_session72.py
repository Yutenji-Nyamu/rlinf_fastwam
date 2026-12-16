"""Bounded replay in a clean copy of the performance template."""
from sim_width65 import s,HERE,wave
import sys, os, traceback, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from sim_initial70 import install

def five(root):
    env=s.environment(5)
    env.update(RPENT_CAPTURE_CAMERAS='policy3',SIM_BENCH_TRACE='1',SIM_REPLAY_SHARD='0',SIM_TWIN_TASK='put_object_cabinet')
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
    s.bound([plan['python'],'-uB',HERE/'sim_controls72.py',s.FORMAL,root],e,src,root/'views.log',280,6)

def job(fn,*a):
    print(time.ctime(),fn.__name__,flush=True)
    try:
        fn(*a)
    except Exception:
        traceback.print_exc()

def instrument(src):
    f=src/'sim_profile_build.py'
    code=f.read_text()
    key='if change in ("setup","setup_engine"):'
    assert key in code
    f.write_text(code.replace(key,'if change in ("pool","setup","setup_engine"):',1))
    f=src/'sim_bench61.py'
    code=f.read_text()
    key='            screen=factory(p,seed)'
    assert code.count(key)==1
    f.write_text(code.replace(key,"            stats=[]\n            def measured(folder):\n                config=copy(args)\n                config.output=out/folder\n                new_task=vector_env.class_decorator\n                data={}\n                def monitored(*a,**kw):\n                    task=new_task(*a,**kw)\n                    for key in ('setup_scene','setup_demo','load_camera','load_robot','get_obs','load_actors','check_stable','_update_render'):\n                        method=getattr(task,key,None)\n                        if method:\n                            def timed(*args,_f=method,_k=key,**kw):\n                                t=time.monotonic()\n                                try:return _f(*args,**kw)\n                                finally:data[_k]=data.get(_k,0.)+time.monotonic()-t\n                            setattr(task,key,timed)\n                    return task\n                begin=time.monotonic()\n                with patch.object(vector_env,'class_decorator',monitored):\n                    result=factory(config,seed)\n                data['total']=time.monotonic()-begin\n                stats.append(data.copy())\n                (out/'build72.json').write_text(json.dumps(stats))\n                return result\n            cold=measured('cold')\n            screen=measured('display')\n            screen._cold72=cold"))

def actor(root,asset=False):
    env=s.environment(5)
    env.update(SIM_TWIN_TASK='put_object_cabinet')
    env['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
    if not asset:
        cmd=[HERE/'sim_batch72.py',root]
        log=root/'batch.log'
    else:
        cmd=[HERE/'sim_twin_rt.py','predict',root/'test']
        log=root/'asset.log'
    s.bound([s.setting('--pi05-python'),'-Bu',*cmd],env,s.B/'rpent',log,280,5)

def left(root):
    job(actor,root)
    job(five,root)
    job(actor,root,True)

def right(root):
    job(wave,root,'TG',4,'tg32')
    job(views,root)

if __name__=='__main__':
    root=Path(sys.argv[1])
    install(HERE)
    instrument(HERE)
    with ThreadPoolExecutor(2)as pool:
        tasks=[pool.submit(job,f,root)for f in (left,right)]
        for t in tasks:t.result()
