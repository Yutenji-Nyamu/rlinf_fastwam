"""Isolated rendering comparison and matched closed-loop check, after the width sweep."""
from sim_width65 import wave,s,safe,cf,Path,os,json
import sys,time,shutil
from sim_spatial_run import UPSTREAM

def match(root):
    sim=s
    plan=s.read(sim.FORMAL/'plan.json')
    src=Path(plan["training_source"])
    env={**os.environ,**s.read(sim.FORMAL/'training-environment.json')}
    env.update(CUDA_VISIBLE_DEVICES=s.read(sim.FORMAL/'native-g5.json')["device_view"]["uuid"],
        OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",PYTHONPATH=os.pathsep.join([str(src),str(UPSTREAM),env.get("PYTHONPATH","")]))
    sim.bound([plan["python"],"-uB",root/"src/sim_match65.py",sim.FORMAL,root],env,src,root/'zones.log',380,5)

def twin(root):
    from sim_spatial_run import env6
    out=root/'colour'
    out.mkdir(exist_ok=True)
    for f in (root.parent/'accel60/rt').iterdir():
        if f.name in ('geo.npz','capture.json') or (f.name.startswith('f') and f.name[1:-4].isdigit()) or f.name.startswith('shared-'):
            if not (out/f.name).exists():(out/f.name).symlink_to(f)
    env=s.environment(5)
    env["PYTHONPATH"]+=":"+str(s.B/"ops")
    env["SIM_TWIN_TASK"]="put_object_cabinet"
    scene=env6()
    scene.update(CUDA_VISIBLE_DEVICES=s.read(s.FORMAL/'native-g5.json')['device_view']['uuid'])
    for name,py,launch in [('render',sys.executable,scene),('predict',s.setting('--pi05-python'),env)]:
        s.bound([py,'-Bu',s.OPS/'sim_union65.py',name,out,'--colour'],launch,s.B/'rpent',out/(name+'.log'),490,5)
    print('Twin union',s.read(out/'compact-actions.json')['warp_warp']['arm'],flush=True)

def follow(root):
    print(time.ctime(),'reset and render comparisons',flush=True)
    with cf.ThreadPoolExecutor(2) as pool:
        job=pool.submit(safe,wave,root,'DG',6,'DG96short')
        safe(twin,root)
        if (root/'src/sim_match65.py').exists():safe(match,root)
        job.result()
    if (root/'src/sim_paired65.py').exists():
        from sim_paired65 import run
        safe(run,root)
