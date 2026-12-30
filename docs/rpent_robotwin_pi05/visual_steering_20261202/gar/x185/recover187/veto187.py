"""Evaluate the same fixed pre-grasp re-centering rule on all handover and basket episodes.
A simulated preview reads only the first 160 joint commands, never the archived result.
"""
from cohort187 import *
import contextlib,traceback,subprocess,time
OUT=D/'veto'
def evaluate(r):
    import numpy as np
    from xremedy186_pack import sim
    t=r['t'];s=r['seed'];fp=OUT/f'{t}-{s}.json'
    if fp.exists():return
    bank=sim.bank(t);row=bank['by_seed'][str(s)]
    os.environ['SIM_TWIN_TASK']=sim.tasks[t]
    with np.load(path(t,s)/'tape.npz')as z:
        a=z['states'][1:,:14].astype(float)
        w=np.concatenate([z['world'],z['states'][:,None,26:29],z['states'][:,None,33:36]],axis=1)
    prior=read(D/'grasp'/fp.name)
    use=False;distance=None
    if prior['choice']:
        q,x,_=sim.replay(t,s,row,a[:160],0,w)
        assert q['n']==160
        distance=float(np.linalg.norm(x['w'][-1,0,:2]-x['w'][0,0,:2]))
        # Same 2 cm clearance as the existing handover protection.
        # If the object settles back on its starting footprint, keep the original retry.
        use=distance>.020
    save(fp,dict(seed=s,task=t,reference=r['reactive'],base=prior['base'],edit=prior['edit']if use else prior['base'],
                 choice=prior['choice']if use else None,displacement_m=distance))
def worker(i,n):
    import xremedy186_pack as pack
    os.nice(15);pack.init()
    for r in [q for q in read(D/'cohort.json')['rows']if q['t']==1][i::n]:
        print('check',r['seed'],flush=True)
        with open(os.devnull,'w')as y,contextlib.redirect_stdout(y):evaluate(r)
if __name__=='__main__':
    if len(sys.argv)>2:
        try:worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    from cpu import AP,cfg
    n=int(sys.argv[1])
    OUT.mkdir(exist_ok=True)
    ps=[]
    for i in range(n):
        with (D/f'checkveto{i}.log').open('ab')as out:
            ps.append(subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(i),str(n)],
                        env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=B/'rpent',
                        stdout=out,stderr=out,stdin=subprocess.DEVNULL))
    print('return',[v.wait()for v in ps])
