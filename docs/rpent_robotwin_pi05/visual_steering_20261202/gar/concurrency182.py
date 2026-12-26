"""Measure full, useful admissions at two concurrency levels, keeping all successful episodes."""
from shoot182 import *
from concurrent.futures import ThreadPoolExecutor
def test():
    items=read(A/'study.json')['items']
    # All 32 scanner realignments have real model prefixes and near-identical scene complexity.
    pool=[r for r in items if r['mode']=='recovered_axis'and not(A/'frames'/r['key']/'pass.json').exists()]
    pool.sort(key=lambda r:r['n'])
    if len(pool)<24:raise RuntimeError('Need 24 pending comparable camera episodes')
    # Two waves per GPU. Four versus eight at the same image quality.
    picks=pool[(len(pool)-24)//2:][:24]
    sel={5:picks[1::3],6:[x for i,x in enumerate(picks)if i%3!=1]}
    tag='timing-'+str(time.time_ns())
    (A/'timing.active').write_text(tag)
    def run(card):
        lanes=len(sel[card])//2
        keys=[r['key']for r in sel[card]]
        name=tag+'-'+str(card)
        schedule(name,'study.json',[[k]for k in keys],{card:lanes},True)
        w=A/name
        logs=[json.loads(l)for l in(w/'history.jsonl').read_text().splitlines()]
        idx=card-5
        peak=max(x['gpu'][idx][1]for x in logs)
        rows=[read(A/'frames'/k/'pass.json')for k in keys if (A/'frames'/k/'pass.json').exists()]
        warm=lanes*sum(r['measured']for r in rows)/max(1,sum(r['seconds']for r in rows))
        run_rate=lanes*sum(r['measured']for r in rows)/max(1,sum(r['seconds']-r['setup_s']for r in rows))
        return dict(card=card,lanes=lanes,n=len(rows),complete=len(rows)==len(keys),
              wall=logs[-1]['elapsed'],peak_mib=peak,available=min(l['free_host_GiB']for l in logs),
              frames=sum(r['measured']for r in rows),rate=sum(r['measured']for r in rows)/logs[-1]['elapsed'],
              warm=warm,active=run_rate,max_error=max((max(r['qerr'],r['werr'])for r in rows),default=None))
    with ThreadPoolExecutor(2)as ex:rows=list(ex.map(run,[5,6]))
    ok=[r for r in rows if r['complete']and r['max_error']<1e-5 and r['peak_mib']<75500]
    if not ok:raise RuntimeError(str(rows))
    selected=max(ok,key=lambda r:r['warm'])
    save(A/'timed182.json',dict(results=rows,selected=selected['lanes'],spp=8))
    print('film',rows,selected['lanes'],flush=True)
if __name__=='__main__':
    assert os.environ.get('GAR_RECORD_SPP')=='8'
    # Use the same scheduled handoff as the film test. No extra handoff mid-job.
    if not (A.parents[1]/'handoff182/cache-choice.json').exists():
        with (A/'cold-compare.log').open('ab')as f:
            status=subprocess.run([sys.executable,'-Bu',str(A/'train182.py'),'cache'],stdout=f,stderr=f)
        if status.returncode:
            print('Cold comparison incomplete. Preserve the working full-graph prefill.',flush=True)
    with (A/'frames.lock').open('a+')as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        test()
