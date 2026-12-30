"""What would the uncorrected prefix replay do under the same qpos controller?"""
from replay187 import *
def one(r):
    t,s=r['t'],r['seed'];d=D/'control'/(key(t,s)+'.json')
    if d.exists():return
    with np.load(path(t,s)/'tape.npz')as z:q,w=z['states'],z['world']
    a=q[1:,:14].astype(float)
    row=pack.sim.bank(t)['by_seed'][str(s)]
    os.environ['SIM_TWIN_TASK']=pack.sim.tasks[t]
    # stop at the same deadline, not after injecting extra actions
    z,rec=pack.replay(t,s,row,np.empty((0,16)),a,{},strict=False)
    point=min(40,rec['n'])
    rec.update(seed=s,t=t,qtarget_hash=digest(a),threshold_step=point,
           object_prefix_error_mm=float(1000*np.linalg.norm(w[:point+1]-z['w'][:point+1,:-2],axis=-1).max()))
    save(d,rec)
def worker(i,n):
    global np,pack
    import numpy as np,xremedy186_pack as pack
    os.nice(15);pack.init()
    for r in jobs()[i::n]:
        print('check',r['t'],r['seed'],flush=True)
        with open(os.devnull,'w')as y,contextlib.redirect_stdout(y):one(r)
if __name__=='__main__':
    if len(sys.argv)>2:
        try:worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    from cpu import AP,cfg
    n=int(sys.argv[1])
    (D/'control').mkdir(exist_ok=True)
    ps=[]
    for i in range(n):
        with (D/f'ctrl{i}.log').open('ab')as out:
            ps.append(subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(i),str(n)],
                        env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=B/'rpent',
                        stdout=out,stderr=out,stdin=subprocess.DEVNULL))
    print('return',[v.wait()for v in ps])
