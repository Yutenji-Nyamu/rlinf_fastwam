"""Dispatch only the frozen policy comparison; no model update."""
from sim_width65 import s,HERE,os,Path

def run(root):
    from sim_spatial_run import UPSTREAM
    plan=s.read(s.FORMAL/'plan.json')
    src=Path(plan['training_source'])
    env={**os.environ,**s.read(s.FORMAL/'training-environment.json')}
    env.update(CUDA_VISIBLE_DEVICES=s.read(s.FORMAL/'native-g6.json')['device_view']['uuid'],
               OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",PYTHONPATH=os.pathsep.join([str(src),str(UPSTREAM),env.get("PYTHONPATH","")]))
    s.bound([plan['python'],'-uB',HERE/'sim_noise66.py',s.FORMAL,root],env,src,root/'compare.log',500,6)
