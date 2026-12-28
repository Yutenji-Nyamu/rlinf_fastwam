"""Reproduce collection without GPU access. Run from the same installation as eval182."""
import os, sys, subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
A=P.parent/'five182';M=P.parent;G=M.parent;B=G.parents[2];D=G/'handoff182/recovery185'
sys.path[:0]=[str(A),str(M/'multi181'),str(B/'ops'),str(M),str(G/'eval182ext')]
from cabinet_collect113 import cpu_env
from size_runtime import AP
cfg=cpu_env()
cfg['PYTHONPATH']=os.pathsep.join(map(str,(P,A,G/'eval182ext',G/'native141',M,M/'multi181',B/'ops',
                         B/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar',cfg['PYTHONPATH'])))
assert cfg['CUDA_VISIBLE_DEVICES']=='' and cfg['VK_DRIVER_FILES']=='/dev/null'
def run(name,*args):
    subprocess.run([AP,'-Bu',P/name,*args],cwd=B/'rpent',env=cfg,check=True)
def wave(name,tag,n):
    workers=[]
    for k in range(n):
        log=D/f'{tag}-{k}.log'
        with log.open('a')as stream:
            p=subprocess.Popen([AP,'-Bu',P/name,str(k),str(n)],cwd=B/'rpent',env=cfg,
                             stdin=subprocess.DEVNULL,stdout=stream,stderr=stream)
            log.with_suffix('.pid').write_text(str(p.pid))
            workers.append(p)
    return workers
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    if not (D/'frozen.json').exists():
        run('rebuild.py')
        workers=wave('rebuild.py','worker',12)
        run('signals.py')
        workers.extend(wave('teacher.py','second',8))
        codes=[p.wait() for p in workers]
        assert not any(codes) and not (D/'hold').exists(),codes
        run('freeze.py','--freeze')
    else:run('freeze.py')
