"""Use spare CPU lanes for the longest pending scans. Existing completed rows are untouched."""
import force187 as f
import os,sys,subprocess
from pathlib import Path
if __name__=='__main__':
    if len(sys.argv)>1:
        import xremedy186_pack as pack
        import traceback
        os.nice(15)
        try:
            pack.init()
            item=next(r for r in f.read(f.D/'commands187.json')if r['t']==4 and r['seed']==int(sys.argv[1]))
            f.evaluate(item)
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    rows=[q for q in f.read(f.D/'commands187.json')if q['goals']]
    from cpu import AP,cfg
    ps=[]
    for i in range(6):
        todo=[r for r in rows[i::6]if not(f.OUT/f"{r['t']}-{r['seed']}.json").exists()]
        if not todo or not todo[-1]['t']==4 or len(todo)<2 or sum(r['steps'][1]for r in todo[:-1])<500:continue
        if os.getloadavg()[0] > len(os.sched_getaffinity(0))*.7:break
        seed=todo[-1]['seed']
        with (f.D/f'assistforce-{seed}.log').open('ab')as out:
            ps.append(subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(seed)],
                        env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=f.B/'rpent',
                        stdout=out,stderr=out,stdin=subprocess.DEVNULL))
            print('worker',seed,flush=True)
    print('exit',[x.wait()for x in ps])
