"""Compare the same untruncated final X-GAR proposal under two duration policies.
No change to the live scene runner or model predictions. One physics process per batch.
"""
from replayall187 import *
import lastchunk187 as tail
source=H/'poolplus186/full/x186/eval/step-050000/scores/autonomous'
fixed=tail.cases
dest=D/'both187'
def run(folders):
    import xremedy186_pack as pk
    from unittest.mock import patch
    tail.cases=dest
    pk.init()
    with patch.object(pk,'init',lambda:None):
        for folder in folders:
            t,s=int(folder.parents[1].name),int(folder.name)
            key=f'{t}-{s}.json'
            if (dest/key).exists():continue
            if (fixed/key).exists():
                before=read(fixed/key)
                assert before['seed']==s and before['t']==t and before['original_steps']==read(folder/'result.json')['steps']
                save(dest/key,before)
                continue
            tail.observe(folder)
def summary():
    rows=[read(k)for k in dest.glob('[0-4]-*.json')]
    report=[]
    for i in [0,1,2,3,4,None]:
        cohort=[r for r in rows if i is None or r['t']==i]
        ref=[read(out/f"{r['t']}-{r['seed']}.json") for r in cohort]
        row=dict(t=i,n=len(cohort),native=sum(a['original']for a in ref))
        for m in ['constant','pred']:
            row[m]=dict(ok=sum(r[m]['ok']for r in cohort),stable=sum(r[m]['ok'] and r[m]['stable'] for r in cohort),
                        gain=sum(r[m]['ok']and not a['original']for r,a in zip(cohort,ref)),
                        lost=sum(a['original']and not r[m]['ok']for r,a in zip(cohort,ref)))
        report.append(row)
    save(dest/'state.json',report)
    return report[-1]
if __name__=='__main__':
    if len(sys.argv)>1:
        try:
            physics_imports()
            with open(os.devnull,'w') as f, contextlib.redirect_stdout(f):
                run([Path(n)for n in sys.argv[1:]])
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    from cpu import AP,cfg
    import concurrent.futures as cf
    dest.mkdir(exist_ok=True)
    os.nice(12)
    def replay(folders):
        return subprocess.call([AP,'-Bu',str(Path(__file__).resolve()),*folders],cwd=B/'rpent',
             env=dict(cfg,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdin=subprocess.DEVNULL)
    with (dest/'run.lock').open('a+')as lck,cf.ThreadPoolExecutor(max_workers=5)as pool:
        fcntl.flock(lck,fcntl.LOCK_EX|fcntl.LOCK_NB)
        groups=[sorted(p.parent for p in (source/str(i)/'5').glob('*/result.json'))for i in range(5)]
        assert all(len(z)==48 for z in groups)
        order=[p for group in zip(*groups)for p in group]
        blocks=[order[i:i+5]for i in range(0,len(order),5)]
        for j,rc in enumerate(pool.map(replay,blocks)):
            print(time.ctime(),j,rc,summary(),flush=True)
        missing=[d for d in order if not (dest/f"{d.parents[1].name}-{d.name}.json").exists()]
        for folder in missing:assert replay([folder])==0
        assert summary()['n']==240
