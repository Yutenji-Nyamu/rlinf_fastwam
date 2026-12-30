"""CPU RT2 replay after round-trip substep recording, including final 200 substeps."""
from cohort187 import *
import contextlib,traceback,subprocess
from plans187 import load
def worker(i):
    import xremedy186_pack as pk
    pk.init()
    f=sorted((H/'recoverwide/frames').glob('*/plans.npz'))[i]
    source=read(f.parent/'pass.json');t=source['t'];s=source['seed']
    test=load(*sorted((D/'test'/str(i)).glob('*.npz')))
    orig=pk.load(f.parent/'execution.npz')
    row=pk.sim.bank(t)['by_seed'][str(s)]
    _,rec=pk.replay(t,s,row,orig['ee'],orig['act'][len(orig['ee']):],test,validate=orig)
    assert rec['ok'] and rec['stable'] and rec['error']==0
    save(D/'test'/str(i)/'physical.json',dict(t=t,seed=s,**rec))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:
            with open(os.devnull,'w')as y,contextlib.redirect_stdout(y):worker(int(sys.argv[1]))
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    from cpu import AP,cfg
    procs=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(i)],
           env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=B/'rpent',
           stdin=subprocess.DEVNULL)for i in range(5)]
    assert [p.wait()for p in procs]==[0]*5
    save(D/'plancheck_full.json',[dict(read(D/'test'/str(i)/'physical.json'),**r)for i,r in enumerate(read(D/'plancheck.json'))])
    print('approved: CPU replay')
