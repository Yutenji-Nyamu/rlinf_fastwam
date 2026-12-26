"""Compare throughput with real complete sequences. Every passed clip is used once."""
from shoot182 import *
from concurrent.futures import ThreadPoolExecutor
def choose():
    collection=read(A/'study.json')['items']
    by=collections.defaultdict(list)
    for r in collection:
        if r['t']==4 and r['mode']=='altitude' and r['i']>1 and not (A/'frames'/r['key']/'pass.json').exists():
            by[r['i']].append(r)
    seq=[(sum(x['n']for x in rs),[x['key'] for x in rs])for rs in by.values()if len(rs)==3]
    seq.sort()
    mid=min(len(seq)-6,max(0,len(seq)//2-3))
    assert len(seq)>=6
    return [job for _,job in seq[mid:mid+6]]
def main():
    plan=A.parents[1]/'handoff182'
    if '--handoff'in sys.argv:
        while True:
            stage=read(plan/'running.json')['stage']
            if stage=='gar182_bench_done':break
            if stage!='gar182_probe' or(A/'hold.frames').exists():return
            time.sleep(5)
    os.environ['GAR_RECORD_SPP']='8'
    jobs=choose()
    run=str(time.time_ns())
    (A/'lateral.active').write_text(run)
    with ThreadPoolExecutor(2)as pool:
        fut=[]
        for c,k,ids in [(5,2,[1,4]),(6,4,[0,2,3,5])]:
            fut.append(pool.submit(schedule,f'film{c}-{run}','study.json',[jobs[i]for i in ids],{c:k},True))
        for f in fut:f.result()
    rows=[]
    for c,k,ids in [(5,2,[1,4]),(6,4,[0,2,3,5])]:
        w=A/f'film{c}-{run}'
        records=[]
        for i in ids:
            for key in jobs[i]:
                p=A/'frames'/key/'pass.json'
                if p.exists():records.append(read(p))
        if not records:continue
        sec=read(w/'current.json')['elapsed']
        n=sum(z['frames']for z in records);m=sum(z['measured']for z in records)
        warm=k*m/sum(r['seconds']-r['setup_s']for r in records)
        rows.append(dict(lanes=k,episodes=len(records),seconds=sec,full=n,unique=m,fps=m/sec,warm_fps=warm,
                         exact=max(z['werr']for z in records),reused=sum(z['reuse']for z in records)))
    save(A/f'film-{run}.json',rows)
    print(rows,flush=True)
if __name__=='__main__':
    with (A/'frames.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        main()
