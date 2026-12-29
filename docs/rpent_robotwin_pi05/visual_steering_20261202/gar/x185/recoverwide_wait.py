"""One requested 4k checkpoint handoff. Does not issue any training command."""
import time,sys,os
from recoverwide_gpu import H,X,D,usage,read
def start():
    run=H/'x186'
    mark=run/'run/yielded.json'
    assert (run/'request-yield').exists() or (mark.exists()and read(mark)['step']==4000)
    stop=time.time()+360
    while time.time()<stop and not (D/'hold').exists():
        if mark.exists():
            r=read(mark);assert r['step']==4000 and r['exit']==75
            check=usage()
            if max(g[1]for g in check['gpu'])<512:
                print('checkpoint and GPUs available',r['step'],check,flush=True)
                os.execv(sys.executable,[sys.executable,'-Bu',str(X/'recoverwide_gpu.py'),'record','24'])
        time.sleep(1.5)
    raise RuntimeError('No idle checkpoint handoff')
if __name__=='__main__':start()
