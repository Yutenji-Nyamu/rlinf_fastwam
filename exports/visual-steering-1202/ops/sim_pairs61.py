"""Use the Dojo warm-up window for the fixed-width TG performance template."""
from sim_finish61 import paired,Path,sys,ThreadPoolExecutor,s,os
from sim_batch61 import run
root=Path(sys.argv[1])
def bench():
    run(root)
    env=s.environment(6)
    env.update(SIM_TWIN_TASK='put_object_cabinet')
    env['PYTHONPATH']+=os.pathsep+str(s.B/"ops")
    s.bound([s.setting('--pi05-python'),'-Bu',root/'src/sim_act61.py',root],env,s.B/'rpent',root/'paired/probe.log',410,6)
with ThreadPoolExecutor(1) as pool:
    group=pool.submit(bench)
    try:paired(root,"policy3")
    finally:group.result()
