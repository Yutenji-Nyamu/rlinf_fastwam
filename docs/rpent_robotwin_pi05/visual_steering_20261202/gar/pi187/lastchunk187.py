"""Conditional audit of failure after exact command truncation. Do not pool these cases with the unselected set."""
from replayall187 import *
cases=D/'alltail187'
def observe(folder):
    import xremedy186_pack as pk
    pk.init()
    t,s=int(folder.parents[1].name),int(folder.name)
    r=read(folder/'result.json')
    row=pk.sim.bank(t)['by_seed'][str(s)]
    with np.load(folder/'tape.npz') as tape:
        sent=tape['commands']
        full=tape['proposal'].reshape(-1,16)[:r['limit']]
        assert np.array_equal(sent,full[:len(sent)])
        ref=tape['world']
    res={}
    for mode in ['pred','constant']:
        obj=Predict(full,mode)
        states,y=pk.replay(t,s,row,full,np.empty((0,14)),{},shoot=obj,strict=False)
        n=min(len(ref),len(states['w']))
        assert states['w'][:n,:-2].shape==ref[:n].shape
        err=np.linalg.norm(ref[:n]-states['w'][:n,:-2],axis=-1).max(axis=1)
        jump=np.flatnonzero(err>.01)
        res[mode]=dict(n=int(y['n']),ok=bool(y['ok']),stable=bool(y['stable']),max_world_mm=round(float(err.max()*1000),3),
                first_cm=int(jump[0])if len(jump)else None)
    save(cases/f'{t}-{s}.json',dict(t=t,seed=s,original_steps=r['steps'],end=len(full),original_stable=r['stable'],**res))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:
            with open(os.devnull,'w')as f,contextlib.redirect_stdout(f):observe(Path(sys.argv[1]))
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    from cpu import AP,cfg
    import concurrent.futures as cf
    os.nice(10)
    cases.mkdir(exist_ok=True)
    source=H/'poolplus186/full/x186/eval/step-050000/scores/autonomous'
    def run(item):
        folder=source/str(item['t'])/'5'/str(item['seed'])
        return subprocess.call([AP,'-Bu',str(Path(__file__).resolve()),str(folder)],cwd=B/'rpent',
             env=dict(cfg,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdin=subprocess.DEVNULL)
    with (cases/('backfill.lock' if os.getenv('RECHECK187') else 'guard.lock')).open('a+')as fd, cf.ThreadPoolExecutor(max_workers=4)as pool:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        futures={}
        while True:
            for file in out.glob('[0-4]-*.json'):
                if file.name in futures or (cases/file.name).exists():continue
                r=read(file)
                if r['original'] and not r['success']:futures[file.name]=pool.submit(run,r)
            if os.getenv('RECHECK187'):break
            try:
                with (out/'run.lock').open('r')as parent:
                    fcntl.flock(parent,fcntl.LOCK_SH|fcntl.LOCK_NB)
                    break
            except BlockingIOError:time.sleep(15)
        print({n:k.result()for n,k in futures.items()},flush=True)
