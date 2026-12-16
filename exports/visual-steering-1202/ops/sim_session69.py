"""Short, paired, native-scene replay and archived camera sensitivity. No new Isaac instance."""
import concurrent.futures as cf
import time, traceback, shutil, sys, os
from pathlib import Path
from sim_width65 import s,HERE

def run(fn,*args):
    print(time.ctime(),fn.__name__,args,flush=True)
    try:fn(*args)
    except Exception:traceback.print_exc()

def env(card):
    e=s.environment(card)
    e.update(SIM_BENCH_TRACE='1', SIM_REPLAY_SHARD='0',SIM_TWIN_TASK='put_object_cabinet')
    e['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
    return e

def screen(rank):
    case=root/'screens'/str(rank)
    case.mkdir(parents=True)
    shutil.copyfile(root.parent/'accel59/width/TG'/str(rank)/'group.npz',case/'group.npz')
    s.bound([s.AP,'-Bu',HERE/'sim_screen69.py',case,str(rank)],env(6),s.B/'rpent',case/'screen.log',490,6)

def views():
    plan=s.read(s.FORMAL/'plan.json')
    src=Path(plan['training_source'])
    e={**os.environ,**s.read(s.FORMAL/'training-environment.json')}
    e.update(CUDA_VISIBLE_DEVICES=s.read(s.FORMAL/'native-g6.json')['device_view']['uuid'],
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONPATH=os.pathsep.join([str(src),e.get('PYTHONPATH','')]))
    s.bound([plan['python'],'-uB',HERE/'sim_view69.py',s.FORMAL,root],e,src,root/'views.log',280,6)

def material():
    s.bound([s.AP,'-uB',HERE/'sim_uv69.py',root/'materials'],env(5),s.B/'rpent',root/'uv.log',110,5)

def independent():
    # Same twelve seeds and planning pool. Measure whether initial obs is repeated at zero physical steps.
    case=root/'TE'/'case'
    case.mkdir(parents=True)
    s.bound([s.AP,'-Bu',HERE/'sim_trial_twin.py','TE',case,'pool'],env(5),s.B/'rpent',case/'run.log',480,5)
    ref=root.parent/'accel60/TE/repeat/0/case'
    s.save(root/'TE'/'check.json',s.compare('TE',ref,case))

def five():
    run(material)
    run(independent)
def six():
    with cf.ThreadPoolExecutor(4) as pool:list(pool.map(lambda i:run(screen,i),range(4)))
    run(views)

def trace_first():
    p=HERE/'sim_profile_build.py'
    text=p.read_text()
    key='        task.load_camera=cameras'
    assert text.count(key)==1
    code="""        obs=task.get_obs
        def read(*a,**kw):
            import hashlib
            start=perf_counter()
            val=obs(*a,**kw)
            dt=perf_counter()-start
            rgb=[val['observation'][n]['rgb'] for n in ('head_camera','left_camera','right_camera')]
            row=dict(i=lane,step=int(getattr(task,'take_action_cnt',0)),wall=dt,
                     h=[hashlib.sha256(x.tobytes()).hexdigest() for x in rgb])
            with (folder/'snaps.jsonl').open('a') as log:print(json.dumps(row),file=log)
            return val
        task.get_obs=read
"""
    p.write_text(text.replace(key,code+key))
if __name__=='__main__':
    root=Path(sys.argv[1])
    trace_first()
    with cf.ThreadPoolExecutor(2)as pool:
        tasks=[pool.submit(f)for f in (five,six)]
        for t in tasks:t.result()
