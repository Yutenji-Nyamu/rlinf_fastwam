"""Optional CPU-only check from the five182 directory using saved first proposals."""
import json,os,sys,time,subprocess,select,hashlib
from pathlib import Path
import numpy as np
A=Path.cwd(); G=A.parents[1]; O=G.parents[2]/'ops'; E=G/'eval182ext'
sys.path[:0]=[str(O),str(O/'gar')]
from cabinet_collect113 import cpu_env
from size_runtime import AP
cfg=cpu_env()
cfg.update(PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join([str(E),str(O.parent/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'),cfg['PYTHONPATH']]))
assert cfg['CUDA_VISIBLE_DEVICES']=='' and cfg['VK_DRIVER_FILES']=='/dev/null'
def request(seed):
    src=G/'handoff182/throughput-check/lanes-24/0/5'/str(seed)
    with np.load(src/'tape.npz') as t:
        return json.dumps(dict(reset=True,seed=seed,past=[],xyz=t['world'][0].ravel().tolist(),proposal=t['proposal'][0].tolist()))
requests={i:request(i) for i in (0,8)}
def series(seeds):
    times=[]
    start=time.monotonic()
    with subprocess.Popen([AP,'-Bu',str(E/'reactive142.py')],cwd=O.parent/'rpent',env=cfg,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)as child:
        try:
            for i in seeds:
                child.stdin.write(requests[i]+'\n');child.stdin.flush()
                if not select.select([child.stdout],[],[],165)[0]:raise TimeoutError
                reply=json.loads(child.stdout.readline())
                assert 'error' not in reply,reply
                end=time.monotonic();times.append((i,round(end-start,3),reply['decision']['reason'],hashlib.sha256(json.dumps(reply,sort_keys=True).encode()).hexdigest()[:16]))
                start=end
        finally:
            child.stdin.close()
            try:child.wait(7)
            except subprocess.TimeoutExpired:child.terminate();child.wait()
    return times
if __name__=='__main__':
    a=series([0,8,0]);b=series([8,0,8])
    for seed in (0,8):
        assert len({digest for i,_,_,digest in a+b if i==seed})==1
    print(json.dumps([a,b]))
