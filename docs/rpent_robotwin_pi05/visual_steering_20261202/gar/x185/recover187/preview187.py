"""Evaluate the same fixed pre-grasp re-centering rule on all handover and basket episodes.
A simulated preview reads only the first 160 joint commands, never the archived result.
"""
from cohort187 import *
import contextlib,traceback,subprocess,time
OUT=D/'preview'
def assess(t,y):
    """Use the 160-action preview only, before execution. Suppress late catches and false recentering."""
    import numpy as np
    w=y['w'];h=w[:,0,2]-w[0,0,2]
    if len(h)<161:return True
    if t==1:
        return bool(h[-1]>.06 and h[-30:].min()>.035)
    inside=np.abs(w[-1,0]-w[-1,1]).sum()<.15
    return bool(inside and h[-1]>.01 and h.max()>.10)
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
    baseline=D/'grasp'/fp.name
    while not baseline.is_file():
        if (D/'hold').exists():raise SystemExit()
        time.sleep(2)
    prior=read(baseline)
    if not prior['choice']:
        save(fp,dict(prior,held=True,previewed=False))
        return
    ep=sim.make(t,s,row['episode_info'])
    try:arms=[sim.Arm(ep.task.robot,k)for k in ('left','right')]
    finally:sim.close(ep)
    base=prior['base'];trial=base;choice=None
    _,b,_=sim.replay(t,s,row,a[:160],0,w)
    assert len(b['act'])==160
    tested=[]
    for desc,scale,cut,edit in sim.initial(t,row,b['act'],b['q'],b['w'],[],arms):
        assert np.array_equal(edit[:cut],a[:cut])
        q,x,_=sim.replay(t,s,row,edit,cut,b['w'])
        assert q['error']<1e-5
        keep=q['stable']or assess(t,x)
        tested.append(dict(scale=scale,pass_preview=keep,steps=q['n']))
        if keep:
            if scale==1:trial=prior['edit']
            else:
                trial,_,_=sim.replay(t,s,row,np.vstack([edit,a[160:]]),cut,b['w'])
                assert trial['error']<1e-5
            choice=dict(mode=desc,cut=cut,scale=scale)
            break
    save(fp,dict(seed=s,task=t,reference=r['reactive'],base=base,edit=trial,choice=choice,previewed=True,tested=tested))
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
        with (D/f'checkpreview{i}.log').open('ab')as out:
            ps.append(subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(i),str(n)],
                        env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=B/'rpent',
                        stdout=out,stderr=out,stdin=subprocess.DEVNULL))
    print('return',[v.wait()for v in ps])
