"""Isolated CPU counterfactual tests. No CUDA and no task-environment side effects."""
from pathlib import Path
import os,subprocess,sys
from switch155 import M,G,B,read
W=G/'handoff159'
py=Path.home()/'venvs/rlinf-7d07-openpi-robotwin/bin/python'
def run(p):
    out=W/f'{p.parents[1].name}-{p.name}-follow.json'
    if out.is_file() and read(out)['groups']==93:return
    parts=[G/'eval148',G/'native141',B/'ops',B/'inference',B/'training',B/'rlinf',B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar']
    env={**os.environ,'PYTHONPATH':os.pathsep.join(map(str,parts)),'CUDA_VISIBLE_DEVICES':'','JAX_PLATFORMS':'cpu','OMP_NUM_THREADS':'5','MKL_NUM_THREADS':'5','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','USE_TF':'0'}
    subprocess.run([py,'-Bu',M/'response159.py',p,out],cwd=B,env=env,check=True,timeout=3600)
    assert read(out)['groups']==93
if __name__=='__main__':
    if sys.argv[1]=='check':
        from response159 import cases
        a=list(cases())
        print(len(a),sum(len(d[-1])for d in a))
    elif sys.argv[1]=='start':
        from run152 import JOBS
        run(JOBS/'gar152-one/checkpoints/global_step_44000')
    elif sys.argv[1]=='score':
        for p in sys.argv[2:]:run(Path(p))
