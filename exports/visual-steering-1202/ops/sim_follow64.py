"""Isolated rendering comparison and matched closed-loop check, after the width sweep."""
from sim_width64 import wave,s,safe,cf,Path,os,json
from sim_paired64 import paired
from sim_spatial_run import UPSTREAM

def match(root):
    sim=s
    plan=s.read(sim.FORMAL/'plan.json')
    src=Path(plan["training_source"])
    env={**os.environ,**s.read(sim.FORMAL/'training-environment.json')}
    env.update(CUDA_VISIBLE_DEVICES=s.read(sim.FORMAL/'native-g5.json')["device_view"]["uuid"],
        OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",PYTHONPATH=os.pathsep.join([str(src),str(UPSTREAM),env.get("PYTHONPATH","")]))
    sim.bound([plan["python"],"-uB",root/"src/sim_match64.py",sim.FORMAL,root],env,src,root/'zones.log',380,5)

def follow(root):
    with cf.ThreadPoolExecutor(2) as pool:
        job=pool.submit(safe,wave,root,'DG',4,'DG64short')
        safe(match,root)
        job.result()
    if (root/'choice.json').exists():
        print(s.read(root/'choice.json'),flush=True)
        safe(paired,root,'live64')
