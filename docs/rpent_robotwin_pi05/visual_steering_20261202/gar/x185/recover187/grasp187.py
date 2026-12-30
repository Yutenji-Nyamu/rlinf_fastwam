"""Evaluate the same fixed pre-grasp re-centering rule on all handover and basket episodes.
A simulated preview reads only the first 160 joint commands, never the archived result.
"""
from cohort187 import *
import contextlib,traceback,subprocess,time
OUT=D/'grasp'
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
    ep=sim.make(t,s,row['episode_info'])
    try:arms=[sim.Arm(ep.task.robot,k)for k in ('left','right')]
    finally:sim.close(ep)
    base,b,_=sim.replay(t,s,row,a,0,w)
    k=min(160,len(b['act']))
    opt=next(sim.initial(t,row,b['act'][:k],b['q'][:k+1],b['w'][:k+1],[],arms),None)
    choice=None;trial=base
    if opt:
        desc,scale,cut,edit=opt
        assert len(edit)==k and np.array_equal(edit[:cut],a[:cut])
        trial,changed,_=sim.replay(t,s,row,np.vstack([edit,a[k:]]),cut,b['w'])
        assert trial['error']<1e-5
        choice=dict(mode=desc,cut=cut,scale=scale)
    save(fp,dict(seed=s,task=t,reference=r['reactive'],base=base,edit=trial,choice=choice))
def worker(i,n):
    import xremedy186_pack as pack
    os.nice(15);pack.init()
    for r in [q for q in read(D/'cohort.json')['rows']if q['t']in (1,2)][i::n]:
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
        with (D/f'checkgrab{i}.log').open('ab')as out:
            ps.append(subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(i),str(n)],
                        env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=B/'rpent',
                        stdout=out,stderr=out,stdin=subprocess.DEVNULL))
    print('return',[v.wait()for v in ps])
