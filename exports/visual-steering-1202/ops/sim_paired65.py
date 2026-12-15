"""Run the paired, live head-camera probe after the concurrency benchmark."""
from sim_bench61 import s,sys,Path,time,shutil,traceback,ThreadPoolExecutor,os
from sim_spatial_run import UPSTREAM
def paired(root,tag,rank):
    case=root/tag/str(rank)/'case'
    worker=case/'worker'
    worker.mkdir(parents=True)
    shutil.copyfile(root.parent/'accel59/width/DE/0/tape.npz',case.parent/'tape.npz')
    caches=['accel60/DE/cache-0','accel60/DE/cache-1','accel61/one16/0/cache']
    (case.parent/'cache').symlink_to(root.parent/caches[rank])
    plan=s.read(s.FORMAL/'plan.json')
    src=Path(plan["training_source"])
    env={**os.environ,**s.read(s.FORMAL/'training-environment.json')}
    env.update(CUDA_VISIBLE_DEVICES=s.read(s.FORMAL/'native-g6.json')["device_view"]["uuid"],
        OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",PYTHONPATH=os.pathsep.join([str(src),str(UPSTREAM),env.get("PYTHONPATH","")]))
    def policy():
        try:s.bound([plan["python"],"-uB",s.OPS/"sim_live65.py",s.FORMAL,root,worker],env,src,case/'policy.log',1650,6)
        except Exception:
            (worker/'failed').touch()
            raise
    with ThreadPoolExecutor(1) as pool:
        job=pool.submit(policy)
        try:s.dojo(case,'DE','head_pair65',5,shard=rank%2)
        except Exception:
            (worker/'failed').touch()
            raise
        finally:job.result()
    assert (worker/'done').is_file()
    print((worker/'completed-waves.jsonl').read_text()[-550:],flush=True)

def reset(root,i):
    # Same card, four matched workers. Keep the 200 simulation steps unchanged.
    j=i%2
    case=root/'reset65'/str(i)/'case'
    case.mkdir(parents=True)
    cache=['accel61/two8/0/cache','accel61/two8/1/cache','accel61/policy3/0/cache','accel64/live64/0/cache'][i]
    (case.parent/'cache').symlink_to(root.parent/cache)
    shutil.copyfile(root.parent/f'accel59/width/DE/{j}/tape.npz',case.parent/'tape.npz')
    change='eval_stride20' if i in (1,2) else 'ref'
    start=time.monotonic()
    s.dojo(case,'DE',change,5,shard=j)
    m=s.read(case/'worker/measurement.json')
    s.save(case.parent/'stats.json',dict(shard=j,change=change,seconds=time.monotonic()-start,reset=m['reset_s'],
        nested=m['reset_nested'],step=m['step_s'],diff=s.compare('DE',root.parent/f'accel60/DE/repeat/{j}/case',case)))
def run(root):
    from sim_width65 import safe
    from importlib import reload
    reload(s)
    print(time.ctime(),'native twins, two candidate groups and reset controls',flush=True)
    with ThreadPoolExecutor(7) as pool:
        jobs=[pool.submit(safe,paired,root,'live65',i)for i in range(3)]
        jobs.extend(pool.submit(safe,reset,root,i)for i in range(4))
        for job in jobs:job.result()
    if (root/'src/sim_repeat65.py').is_file():
        from sim_repeat65 import verify
        safe(verify,root)
