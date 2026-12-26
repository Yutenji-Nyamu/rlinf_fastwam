"""Measure full, useful admissions at two concurrency levels, keeping all successful episodes."""
from shoot182 import *
from concurrent.futures import ThreadPoolExecutor
def test():
    items=read(A/'study.json')['items']
    # Measure matched sources at identical quality; count all accepted take variants for training.
    styles=('fast','careful','lift_high')
    groups=collections.defaultdict(dict)
    for x in items:
        if x['t']==4 and x['mode']in styles and not (A/'frames'/x['key']/'pass.json').exists():
            groups[x['i']][x['mode']]=x
    groups=sorted([[g[m]for m in styles]for g in groups.values()if len(g)==3],
                  key=lambda g:sum(r['n']for r in g))
    counts={5:8,6:15}
    n=sum(counts.values())
    if len(groups)<n:raise RuntimeError('Need matching scenes')
    groups=groups[(len(groups)-n)//2:][:n]
    selected={int(n*(i+.5)/counts[5])for i in range(counts[5])}
    sel={c:[g for i,g in enumerate(groups)if (i in selected)==(c==5)]for c in counts}
    assert all(len(sub)==counts[c]for c,sub in sel.items())
    tag='timing-'+str(time.time_ns())
    (A/'timing.active').write_text(tag)
    def run(card):
        lanes=counts[card]
        jobs=[[r['key']for r in g]for g in sel[card]]
        keys=sum(jobs,[])
        name=tag+'-'+str(card)
        schedule(name,'study.json',jobs,{card:lanes},True)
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
              warm=warm,active=run_rate,
              actions_per_scene=sum(r['n'] for r in rows)/lanes,
              cold=sum(r['seconds'] for r in rows if not r['display_reuse']),
              warm_rate=lanes*sum(r['measured'] for r in rows if r['display_reuse'])/
                         max(1,sum(r['seconds'] for r in rows if r['display_reuse'])),max_error=max((max(r['qerr'],r['werr'])for r in rows),default=None))
    with ThreadPoolExecutor(2)as ex:rows=list(ex.map(run,[5,6]))
    ok=[r for r in rows if r['complete']and r['max_error']<1e-5 and r['peak_mib']<75500]
    if not ok:raise RuntimeError(str(rows))
    selected=max(ok,key=lambda r:r['warm_rate'])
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
        if not (A/'branch-pass.json').exists():
            from rehearse182 import certify
            certify()
        test()
