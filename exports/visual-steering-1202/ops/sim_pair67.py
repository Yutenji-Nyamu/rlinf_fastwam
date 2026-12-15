"""Dispatch only the frozen policy comparison; no model update."""
from sim_width65 import s,HERE,os,Path

def render_fault(root):
    # Keep completed measurements, never automatically retry native workers after a device fault.
    for key in ('DE','DG'):
        for log in (root/key).glob('*/case/native.log'):
            output=log.read_text(errors='replace').lower()
            if any(x in output for x in ('error_out_of_device_memory','gpu crash is detected','error_device_lost','cannot allocate buffer')):
                return True
    return False

def dojo(root):
    from sim_spatial_run import UPSTREAM
    plan=s.read(s.FORMAL/'plan.json')
    src=Path(plan['training_source'])
    env={**os.environ,**s.read(s.FORMAL/'training-environment.json')}
    env.update(CUDA_VISIBLE_DEVICES=s.read(s.FORMAL/'native-g6.json')['device_view']['uuid'],
               OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",PYTHONPATH=os.pathsep.join([str(src),str(UPSTREAM),env.get("PYTHONPATH","")]))
    s.bound([plan['python'],'-uB',HERE/'sim_zones_policy67.py',s.FORMAL,root],env,src,root/'compare.log',500,6)


def twin(root):
    env=s.environment(5)
    env.update(SIM_TWIN_TASK='put_object_cabinet')
    env['PYTHONPATH']+=os.pathsep+str(s.B/'ops')
    s.bound([s.AP,'-uB',HERE/'sim_calibration67.py',root/'calib'],env,s.B/'rpent',root/'capture.log',520,5)
    s.bound([s.setting('--pi05-python'),'-Bu',HERE/'sim_cross67.py',root],env,s.B/'rpent',root/'cross.log',480,5)

def run(root):
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(2)as pool:
        # The Dojo comparison uses archived inputs and does not start Isaac Sim.
        jobs=[pool.submit(f,root) for f in ((dojo,) if render_fault(root) else (dojo,twin))]
        for j in jobs:j.result()
