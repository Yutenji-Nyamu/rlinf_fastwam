"""Separate diagnostic. Hold only the final decoded pose for up to 12 more control ticks."""
from pathlib import Path
import sys, os, subprocess, traceback, contextlib
import xremedy186_pack as pack
from xremedy186_pack import DEST,CASES,read,save,load

def test():
    import numpy as np
    pack.init()
    t,s,_=CASES[1]
    assert (t,s)==(2,41)
    parent=DEST/'control'/pack.key(t,s)
    row=pack.sim.bank(t)['by_seed'][str(s)]
    mixed=load(parent/'execution.npz')
    actions=load(parent/'numerical.npz')
    paths=load(parent/'plans.npz')
    n=len(actions['q'])-1
    cut=len(mixed['ee'])
    z=np.vstack([actions['act'],np.repeat(actions['act'][-1:],12,axis=0)])
    def trial():
        return pack.replay(t,s,row,mixed['ee'],z,paths,strict=False)
    tr,r=trial()
    assert r['n']>=n and np.array_equal(tr['w'][:n+1],actions['w']) and np.array_equal(tr['q'][:n+1],actions['q'])
    rep,v=trial()
    assert r==v and all(np.array_equal(tr[k],rep[k])for k in tr)
    k=r['n']-cut
    save(DEST/'holdcheck.json',dict(controller='cpu_ik_decoded_x',task=t,seed=s,cut=cut,**r,
               extra=r['n']-n,original_stop=n,control=pack.sim.digest(z[:k]),same_prefix=True,repeated=True))
    np.savez_compressed(DEST/'holdcheck.npz',**tr,act=z[:k])
    print(r,file=sys.__stdout__,flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:
        from cpu import AP,B,cfg
        assert cfg['CUDA_VISIBLE_DEVICES']=='' and cfg['VK_DRIVER_FILES']=='/dev/null'
        subprocess.run([AP,'-Bu',str(Path(__file__).resolve()),'cool'],env=dict(cfg,OPENBLAS_NUM_THREADS='1',
            MKL_NUM_THREADS='1',OMP_NUM_THREADS='1'),cwd=B/'rpent',check=True)
    else:
        try:
            os.nice(12)
            with open(os.devnull,'w')as log,contextlib.redirect_stdout(log):test()
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
