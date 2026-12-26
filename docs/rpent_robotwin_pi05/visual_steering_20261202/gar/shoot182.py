"""One data queue on GPUs 5 and 6. A lane handles a whole initial scene for exact prefix reuse."""
from pathlib import Path
import json,time,os,collections,sys,fcntl,traceback,subprocess,threading,statistics,shutil,re
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent/'multi181'))
import queue181 as q
from size_runtime import AP,environment
from size_official_cohort import read,save
def pick(pool):
    units=collections.defaultdict(list)
    for r in read(A/pool)['items']:units[(r['t'],r['i'])].append(r)
    def group(l):
        return [r['key']for r in sorted(l,key=lambda z:(z['style']!='follow',-z.get('common',0),z['mode']))]
    def load(rs):
        return sum(r['n']for r in rs if not (A/'frames'/r['key']/'pass.json').exists())
    ready=[group(l)for l in sorted(units.values(),key=load,reverse=True) if load(l)]
    if pool=='study.json':
        # Give the four demonstration pairs early slots. Scheduling has no effect on training order.
        from compare182 import PAIRS
        early={k for pair in PAIRS.values()for k in pair if not(A/'frames'/k/'pass.json').exists()}
        for shots in ready:shots.sort(key=lambda k:k not in early)
        ready.sort(key=lambda shots:shots[0]not in early)
    return ready
def schedule(name,pool,jobs,lanes,wait=False):
    wave=A/name
    if wait:
        while any(g[1]>512 for g in q.resources()['gpu'] if g[0]in lanes):
            if (A/'hold.frames').exists():return
            time.sleep(5)
    assert all(g[1]<=512 for g in q.resources()['gpu'] if g[0]in lanes)
    assert (A.parent/'multi181/pause').exists() and not(A/'hold.frames').exists()
    wave.mkdir()
    spp=int(os.environ.get('GAR_RECORD_SPP','32'))
    assert spp in (4,8,32)
    save(wave/'config.json',dict(pool=pool,lanes=lanes,spp=spp))
    keys={k for l in jobs for k in l}
    save(wave/'jobs.json',jobs)
    (wave/'next').write_text('0')
    procs={};t0=time.time();boot=collections.Counter();startup=True
    def enough():return not(wave/'stop').exists()and not(A/'hold.frames').exists()
    def launch(card,i):
        name=f'{card}-{i}';x=environment(card)
        x['PYTHONPATH']+=os.pathsep+str(q.O)
        x.update(PYTHONFAULTHANDLER='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RPENT_RAY_SPP=str(spp))
        with (wave/(name+'.log')).open('ab')as log:
            p=subprocess.Popen([AP,'-Bu',A/'record182.py',wave],cwd=q.R,env=x,stdout=log,stderr=log,stdin=subprocess.DEVNULL)
        procs[name]=p;boot[name]+=1
        save(wave/'pids.json',{k:v.pid for k,v in procs.items()})
        print(q.tm(),wave.name,name,p.pid,flush=True)
    for i in range(max(lanes.values())):
        for card in lanes:
            if i>=lanes[card]or len(jobs)<=len(procs):continue
            if not enough():break
            launch(card,i);time.sleep(1.4)
    try:
        while True:
            act=[];stat=q.resources()
            done=[p for p in (A/'frames').glob('*/pass.json') if p.parent.name in keys]
            n=sum(read(p)['n']for p in done)
            for k,p in list(procs.items()):
                code=p.poll()
                if code is None:
                    act.append(k)
                    if time.time()-(wave/(k+'.log')).stat().st_mtime>1500:
                        print('no steps',k,p.pid,flush=True);p.terminate()
                elif enough() and code in (-11,-7,-6) and int((wave/'next').read_text()or 0)<len(jobs)and boot[k]<12:
                    launch(*map(int,k.split('-')));act.append(k)
            stat.update(free_home_GiB=round(shutil.disk_usage(Path.home()).free/2**30,1))
            if stat['free_host_GiB']<85 or stat['free_data_GiB']<40 or stat['free_home_GiB']<60 or any(g[1]>77500 for g in stat['gpu'] if g[0] in lanes):
                (wave/'stop').touch()
            doc=dict(local=q.tm(),elapsed=round(time.time()-t0,1),lanes=act,complete=len(done),target=len(keys),actions=n,**stat)
            save(wave/'current.json',doc)
            with (wave/'history.jsonl').open('a')as f:f.write(json.dumps(doc)+'\n')
            if not act:break
            time.sleep(8)
    finally:
        (wave/'stop').touch()
        for p in procs.values():p.wait()
        save(wave/'exit.json',{k:p.returncode for k,p in procs.items()})
    print('wave done',wave.name,doc,flush=True)
def pilot():
    from concurrent.futures import ThreadPoolExecutor
    pool='query2.json'
    rows=read(A/pool)['items']
    def samples(k,off):
        return [[r['key']]for r in rows if r['mode']=='fast' and r['t']==4][off:off+k]
    with ThreadPoolExecutor(2)as executor:
        fut=[executor.submit(schedule,f'pilot{card}',pool,samples(n,off),{card:n},True)for card,n,off in [(5,2,0),(6,8,2)]]
        for f in fut:f.result()
    assert all(read(A/f'pilot{c}/current.json')['complete']for c in [5,6])
def main():
    if '--after-bank' in sys.argv:
        # Both tasks are foreground work. Wait for ownership, not for a transient dip in GPU usage.
        with (A/'bank.lock').open('a+')as waiting:
            fcntl.flock(waiting,fcntl.LOCK_EX)
        if (A/'hold.frames').exists():return
    with (A/'frames.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        if sys.argv[1]=='pilot':pilot()
        else:
            pool=sys.argv[1];count=int(sys.argv[2])
            cache=A.parents[1]/'handoff182'
            if pool=='study.json' and (cache/'cache-choice.json').exists() and not (cache/'guarded182.json').exists():
                first=read(cache/'cache-choice.json')
                # Compare action-visible keys and both 12-step updates before admitting a prefill optimization.
                if not first['same'] and not first['forward'] and not (A/'hold.frames').exists():
                    with (A/'cold-mask.log').open('ab')as out:
                        ret=subprocess.run([sys.executable,'-Bu',str(A/'train182.py'),'cache-mask'],stdout=out,stderr=out)
                    print('prefix comparison',ret.returncode,flush=True)
                    leader=read(A/'foreground.json')
                    active=A.parents[3]/'queue.json'
                    if leader['name']=='shoot' and active.is_file() and read(active)['stage'].startswith('gar182_'):
                        save(active,dict(leader,stage='gar182_shoot',cards=[5,6],order=read(A/'priority.json')['schedule']))
            for n in range(5):
                jobs=pick(pool)
                if not jobs:break
                if (A/'hold.frames').exists():return
                name='record-'+str(time.time_ns())
                (A/'record.active').write_text(name)
                schedule(name,pool,jobs,{5:count,6:count},True)
                if read(A/name/'current.json')['complete']==0 or (A/'hold.frames').exists():break
            if pick(pool):raise RuntimeError('Unfinished recordings')
            if pool=='study.json':
                from seal182 import verify
                verify()
            save(A/'recorded.json',dict(time=q.tm(),pool=pool))
if __name__=='__main__':main()
