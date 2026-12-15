"""Retest 64-way drawer under exactly the same actor load, and an intermediate 48-way Dojo wave."""
from sim_width65 import s,cf,wave,safe,policy,HERE,os,sys,time
from pathlib import Path
from sim_spatial_run import env6

def crossview(root):
    out=root/'surface'
    out.mkdir()
    for f in (root/'colour').iterdir():
        if f.name in ('geo.npz','capture.json') or (f.name.startswith('f') and f.name[1:-4].isdigit()) or f.name.startswith('shared-'):
            (out/f.name).symlink_to(f.resolve())
    env=s.environment(6)
    env["PYTHONPATH"]+=":"+str(s.B/"ops")
    env["SIM_TWIN_TASK"]="put_object_cabinet"
    for name,py,launch in [('render',sys.executable,env6()),('predict',s.setting('--pi05-python'),env)]:
        s.bound([py,'-Bu',HERE/'sim_surface65.py',name,out,'--colour'],launch,s.B/'rpent',out/(name+'.log'),460,6)
    print('Twin surface',s.read(out/'compact-actions.json')['warp_warp']['arm'],flush=True)

def verify(root):
    # If the short-test timeout interrupted a long loop, only rerun that group.
    from importlib import reload
    from sim_paired65 import paired
    missing=[j for j in range(3) if not (root/f'live65/{j}/case/worker/done').is_file()]
    if missing:
        reload(s)
        print(time.ctime(),'repeat incomplete closed loops',missing,flush=True)
        with cf.ThreadPoolExecutor(3) as pool:
            jobs=[pool.submit(safe,paired,root,'recheck65',j) for j in missing]
            for job in jobs:job.result()
    print(time.ctime(),'DE48 and TG64 policy warm',flush=True)
    with cf.ThreadPoolExecutor(3) as pool:
        tg=pool.submit(safe,wave,root,'TG',8,'TG64')
        de=pool.submit(safe,wave,root,'DE',6,'DE48')
        pi=pool.submit(safe,policy64,root)
        tg.result();pi.result()
        if (HERE/'sim_surface65.py').is_file() and not (root/'surface/compact-actions.json').is_file():
            safe(crossview,root)
        de.result()
        if (root/'hull7-650.npy').is_file():safe(check_masks,root)

def check_masks(root):
    from sim_spatial_run import UPSTREAM
    plan=s.read(s.FORMAL/'plan.json')
    src=Path(plan['training_source'])
    env={**os.environ,**s.read(s.FORMAL/'training-environment.json')}
    env.update(CUDA_VISIBLE_DEVICES=s.read(s.FORMAL/'native-g6.json')['device_view']['uuid'],
               OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",PYTHONPATH=os.pathsep.join([str(src),str(UPSTREAM),env.get("PYTHONPATH","")]))
    s.bound([plan['python'],'-uB',HERE/'sim_hull_policy65.py',s.FORMAL,root],env,src,root/'hull-policy.log',380,6)

def policy64(root):
    env=s.environment(6)
    env.update(SIM_TWIN_TASK="put_object_cabinet")
    env["PYTHONPATH"]+=os.pathsep+str(s.B/'ops')
    s.bound([s.setting('--pi05-python'),'-Bu',HERE/'sim_policy65.py',root,'TG64'],env,s.B/'rpent',root/'policy64.log',1400,6)
