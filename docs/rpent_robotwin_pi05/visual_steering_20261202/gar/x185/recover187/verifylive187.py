"""Replay an already completed Astra V2 X episode from its immutable plans. CPU only."""
from cohort187 import *
import contextlib,traceback,subprocess
from plans187 import load,check
import numpy as np

def one(src):
    import xremedy186_pack as pk
    rec=read(src/'result.json')
    assert rec['policy']=='x' and rec['state']=='official'
    t,s=rec['t'],rec['seed']
    row=pk.sim.bank(t)['by_seed'][str(s)]
    plans=load(src/'plans.npz');status=check(plans)
    with np.load(src/'executed.npz')as z:commands,states,world=[z[k]for k in ('commands','states','world')]
    assert len(commands)==status['commands']==rec['steps'] and len(states)==len(world)==len(commands)+1
    got,score=pk.replay(t,s,row,commands,np.empty((0,14)),plans,strict=False)
    assert score['n']==len(commands)
    err=max(float(np.max(np.abs(a-b)))for a,b in [(got['q'],states[:,:14]),(got['robot'],states[:,14:]),(got['w'][:,:-2],world)])
    assert score['ok']==rec['success'] and score['stable']==rec['stable'] and err<1e-5
    save(D/'live_checks'/(src.name+'.json'),dict(t=t,seed=s,max_error=err,**score,**status))

if __name__=='__main__':
    if len(sys.argv)>1:
        try:
            import xremedy186_pack as pk
            pk.init()
            for p in sys.argv[1:]:
                with open(os.devnull,'w')as out,contextlib.redirect_stdout(out):one(Path(p))
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    from cpu import AP,cfg
    files=[f.parent for f in (H/'astra187/v2').glob('**/live/*-x/result.json')if (f.parent/'plans.npz').exists() and not (D/'live_checks'/(f.parent.name+'.json')).exists()]
    if files:
        print('checking',len(files),flush=True)
        subprocess.run([AP,'-Bu',str(Path(__file__).resolve()),*map(str,files)],env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=B/'rpent',check=True,stdin=subprocess.DEVNULL)
