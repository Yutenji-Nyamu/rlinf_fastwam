"""Replay all native autonomous X186 50k commands, separately from policy-in-the-loop tests."""
import sys,os
# During physics-only replays, SAPIEN's two optional graphics discovery calls
# would otherwise start nvidia-smi twice for every new process.
def physics_imports():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.environ.get('VK_DRIVER_FILES')!='/dev/null':
        return
    run=os.system
    def discover(cmd):
        if cmd=='nvidia-smi > /dev/null 2>&1' and sys._getframe(1).f_globals.get('__name__')=='sapien._vulkan_tricks':
            discover.skipped+=1
            return 1
        return run(cmd)
    discover.skipped=0
    os.system=discover
    try:
        import sapien
    finally:
        os.system=run
    print('physics_only_discovery_skipped',discover.skipped,flush=True)
if len(sys.argv)>1 and os.path.basename(sys.argv[0]) in ('replayall187.py','lastchunk187.py'):
    physics_imports()
from jointpath187 import *
import fcntl
out=D/'all187'
def one(folder):
    import xremedy186_pack as pk
    pk.init()
    t,s=int(folder.parents[1].name),int(folder.name)
    r=read(folder/'result.json')
    assert s==r['seed'] and not r['reactive'] and r['space']=='ee'
    row=pk.sim.bank(t)['by_seed'][str(s)]
    with np.load(folder/'tape.npz')as z:a=z['commands']
    assert a.shape==(r['steps'],16)
    tic=time.perf_counter()
    obj=Predict(a,'constant')
    _,res=pk.replay(t,s,row,a,np.empty((0,14)),{},shoot=obj,strict=False)
    save(out/f'{t}-{s}.json',dict(t=t,seed=s,steps=int(res['n']),native_steps=len(a),compute=obj.cost,total=time.perf_counter()-tic,
        success=bool(res['ok']),stable=bool(res['stable']),original=r['success'],original_stable=r['stable']))
def summarize():
    rows=[read(p)for p in out.glob('[0-4]-*.json')]
    state={}
    for i in range(6):
        sample=[r for r in rows if i==5 or r['t']==i]
        state[str(i)if i!=5 else 'all']=dict(n=len(sample),original=sum(r['original']for r in sample),
            fast=sum(r['success']for r in sample),held=sum(r['success']and r['stable']for r in sample),
            native_held=sum(r['original']and r['original_stable']for r in sample),
            gained=sum(r['success']and not r['original']for r in sample),
            lost=sum(r['original']and not r['success']for r in sample),
            steps=sum(r['steps']for r in sample),seconds=sum(r['total'] for r in sample))
    save(out/'state.json',state)
    return state
if __name__=='__main__':
    if len(sys.argv)>1:
        try:
            with open(os.devnull,'w')as o,contextlib.redirect_stdout(o):one(Path(sys.argv[1]))
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    from cpu import AP,cfg
    import concurrent.futures as cf
    os.nice(10);out.mkdir(exist_ok=True)
    with (out/'run.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source=H/'poolplus186/full/x186/eval/step-050000/scores/autonomous'
        groups=[sorted((source/str(i)/'5').glob('*/result.json')) for i in range(5)]
        assert all(len(g)==48 for g in groups)
        def run(p):
            folder=p.parent
            if (out/f'{folder.parents[1].name}-{folder.name}.json').is_file():return 0
            return subprocess.call([AP,'-Bu',str(Path(__file__).resolve()),str(folder)],cwd=B/'rpent',
             env=dict(cfg,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdin=subprocess.DEVNULL)
        jobs=[r for row in zip(*groups)for r in row]
        assert run(jobs[0])==0
        with cf.ThreadPoolExecutor(max_workers=20)as pool:
            for i,rc in enumerate(pool.map(run,jobs)):
                if i%12==0 or rc:print(time.ctime(),rc,summarize()['all'],flush=True)
        stats=summarize()
        print('done',stats['all'],flush=True)
        assert stats['all']['n']==240
