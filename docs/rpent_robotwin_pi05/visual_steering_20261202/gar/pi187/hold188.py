"""Check the historical terminal-hold fix with the real prefix and official first success."""
from pathlib import Path
import os,sys,subprocess
import recover188 as r
if __name__=='__main__':
    if len(sys.argv)<2:
        from cpu import AP,cfg,B
        sys.exit(subprocess.call([AP,'-Bu',__file__,'worker'],env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),cwd=B/'rpent'))
    import numpy as np,xremedy186_pack as pack,semantic186 as sem,failuremap186 as diag
    pack.init()
    r.sim=pack.sim;r.np=np;r.pack=pack;r.sem=sem;r.diag=diag
    r.D=r.D/'endcheck'
    for p in ['candidate','trials']:(r.D/p).mkdir(exist_ok=True,parents=True)
    t,s=2,129
    src=r.D.parent/'trials'/(r.key(t,s)+'.json')
    # Reuse rejection receipts and rerun any stable-after-release candidates
    # with an 8-tick hold. Only keep actions actually executed to official success.
    r.save(r.D/'trials'/src.name,r.read(src))
    r.repair(t,s)
    os._exit(0)
