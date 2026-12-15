"""Same 16 unique placements. Compare two eight-world Kit applications with one 16-world app."""
from sim_bench61 import s,sys,Path,time,shutil,traceback,ThreadPoolExecutor,np
def wave(root,merge):
    tag='one16' if merge else 'two8'
    card=5 if merge else 6
    prior=root.parent/'accel59/width/DE'
    def worker(i):
        case=root/tag/str(i)/'case'
        case.mkdir(parents=True)
        tape=case.parent/'tape.npz'
        if merge:
            with np.load(prior/'0/tape.npz') as x,np.load(prior/'1/tape.npz') as y:
                np.savez(tape,**{k:np.concatenate([x[k],y[k]]) for k in ('ids','actions')})
        else:shutil.copyfile(prior/str(i)/'tape.npz',tape)
        s.dojo(case,'DE','ref',card,shard=i,eval_width=16 if merge else 8)
        m=s.read(case/'worker/measurement.json')
        return dict(ids=m['ids'],reset=m['reset_s'],execute=m['step_s'],peak=m['peak_sample_gib'],parts=m['reset_callers'])
    start=time.monotonic()
    with ThreadPoolExecutor(2)as pool:records=list(pool.map(worker,range(1 if merge else 2)))
    s.save(root/tag/'wall.json',dict(total=time.monotonic()-start,runs=records))
    print(tag,time.monotonic()-start,flush=True)
if __name__=='__main__':
    root=Path(sys.argv[1])
    try:
        with ThreadPoolExecutor(2)as pool:list(pool.map(lambda j:wave(root,j),(False,True)))
        data=[np.load(root/k/str(i)/'case/worker/observations.npz')for k,i in [('one16',0),('two8',0),('two8',1)]]
        report={}
        for k,x in data[0].items():
            y=np.concatenate([f[k]for f in data[1:]])
            delta=abs(x.astype(float)-y)
            report[k]=dict(max=delta.max(),mean=delta.mean(),different=int(np.count_nonzero(delta)))
        s.save(root/'dojo-compare.json',report)
    except Exception:traceback.print_exc()
