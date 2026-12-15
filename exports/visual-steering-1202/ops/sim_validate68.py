"""Dispatch only the frozen policy comparison; no model update."""
from sim_width65 import s,HERE,os,Path

def dojo(root):
    from sim_spatial_run import UPSTREAM
    plan=s.read(s.FORMAL/'plan.json')
    src=Path(plan['training_source'])
    env={**os.environ,**s.read(s.FORMAL/'training-environment.json')}
    env.update(CUDA_VISIBLE_DEVICES=s.read(s.FORMAL/'native-g6.json')['device_view']['uuid'],
               OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",PYTHONPATH=os.pathsep.join([str(src),str(UPSTREAM),env.get("PYTHONPATH","")]))
    s.bound([plan['python'],'-uB',HERE/'sim_parts_policy68.py',s.FORMAL,root],env,src,root/'localize.log',500,6)


def twin(root):
    env=s.environment(5)
    env.update(SIM_TWIN_TASK='put_object_cabinet')
    env['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
    s.bound([s.setting('--pi05-python'),'-Bu',HERE/'sim_three68.py','predict',root],env,s.B/'rpent',root/'eyes.log',220,5)
    s.bound([s.AP,'-Bu',HERE/'sim_mesh68.py',root/'materials'],env,s.B/'rpent',root/'material.log',110,5)

def probe(root,key):
    import shutil
    case=root/('one'+key)/'0'/'case'
    case.mkdir(parents=True)
    shutil.copyfile(root/key/'0/tape.npz',case.parent/'tape.npz')
    s.dojo(case,key,'ref',s.CASES[key][0],shard=0)

def fresh(cmd,env,cwd,log,seconds,card):
    if log.name=='native.log':
        # Fresh local caches; do not invalidate the prior Kit or production cache.
        cmd=list(cmd)
        cmd[-1]+=' --/crashreporter/enabled=false'
        seconds=230
    return bound(cmd,env,cwd,log,seconds,card)

bound=s.bound
def run(root):
    import time,threading
    import concurrent.futures as cf
    import traceback
    import sim_session67
    stop=sim_session67.stop=threading.Event()
    folder=root/'isolated'
    folder.mkdir()
    thread=threading.Thread(target=sim_session67.monitor,args=(folder,),daemon=True)
    thread.start()
    s.bound=fresh
    def trial(fn,*args):
        print(time.ctime(),'start',fn.__name__,args[1:],flush=True)
        try:fn(*args)
        except Exception:traceback.print_exc()
        print(time.ctime(),'end',fn.__name__,args[1:],flush=True)
    try:
        with cf.ThreadPoolExecutor(2)as pool:
            for j in [pool.submit(trial,probe,root,k)for k in ('DE','DG')]:j.result()
            for j in [pool.submit(trial,f,root)for f in (twin,dojo)]:j.result()
    finally:
        stop.set()
        thread.join(6)
        s.bound=bound
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
