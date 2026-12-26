"""Two-GPU throughput pilot and staged GAR run. Breaks at verified optimizer saves, never at a cache size guess."""
from build182 import *
import contextlib,fcntl,traceback,math,re,statistics
import switch155,maps174,space182
from handoff158 import Q,idle
from rescue166 import memory_error
def mark(name,**r):
    doc=dict(pid=os.getpid(),stage='gar182_'+name,time=time.time(),cards=[5,6],window=160,
             order=read(A/'priority.json')['schedule'],**r)
    write(W/'running.json',doc)
    write(Q,doc)
    with (W/'history.jsonl').open('a')as f:print(json.dumps(doc),file=f)
    print(time.strftime('%F %T'),doc,flush=True)
def tail(p,n=50000):
    if not p.exists():return ''
    with p.open('rb')as f:f.seek(max(0,p.stat().st_size-n));return f.read().decode(errors='replace')
def launch(h,mode):
    idle()
    t=time.time()
    command=[PY,'-Bu',h/'train142.py',mode]
    runenv=dict(env(h),CUDA_VISIBLE_DEVICES='5,6')
    if mode=='run':
        learner='single' if '-single-'in h.name else 'joint'
        job=JOBS/('gar182-drawer'if learner=='single'else'gar182-five')
        last=None
        with subprocess.Popen(command,cwd=B,env=runenv)as ok:
            while True:
                try:ok.wait(timeout=15);break
                except subprocess.TimeoutExpired:last=space182.before_save(learner,job,last)
    else:ok=subprocess.run(command,cwd=B,env=runenv)
    idle()
    if ok.returncode:
        root=h/'trials'if mode!='run' else JOBS/('gar182-drawer' if '-single-'in h.name else 'gar182-five')
        logs=sorted(root.glob('**/launches/*/driver.log'))
        recent=tail(logs[-1],32000) if logs and logs[-1].stat().st_mtime>=t else ''
        err=memory_error(recent)
        raise RuntimeError(f'{mode} {h.name} exit {ok.returncode}, memory failure {err} '+('OOM-kill ' if err else '')+'\n'+recent)
    return time.time()-t
def profile(h,w,l):
    pre=read(h/'cpu182.json')
    start=time.time()
    elapsed=launch(h,'probe')
    a,b=read(h/'passed143.json')['rows']
    for q in (a,b):
        assert q['cache']['shared130'] and q['cache']['warm_batches']>=12-128//w
        assert not q['cache']['conflicts']and not q['cache']['error']
        assert q['step']==12 and sum(q['hist'])==w*6
    samples=[max(x,y) for x,y in zip(a['step_seconds'][5:11],b['step_seconds'][5:11])]
    sec=statistics.median(samples)
    assert math.isfinite(sec)and sec>0
    log=[json.loads(line)for line in (W/'resource.jsonl').read_text().splitlines()if line and line[-1]==']']
    frames=[r for r in log if r[0]>=start]
    d=read(h/'passed143.json')
    assert all(max(v.get(k,0)for v in d['updates'])>0 for k in ('marker','expert'))
    valid=read(W/'smoke'/f'draws{w}.json')['mean_valid']
    return dict(ok=True,width=w,layers=l,seconds=elapsed,median=sec,windows_s=w/sec,valid_actions_s=valid*w/sec,order=pre['order'],
       reserved=[q['reserved']for q in [a,b]],allocated=[q['allocated']for q in [a,b]],hits=[q['cache']['warm_batches']for q in [a,b]],
       host_free_gib=min(r[1]for r in frames)/1024,peak=[max(r[i][0]for r in frames)/1024 for i in (2,3)],
       updates=d['updates'],loss=[[min(q['loss']),max(q['loss'])]for q in (a,b)])
def trial():
    for w in (32,64):
        r=read(deck(w,12,'smoke')/'cpu182.json')
        assert r['count']==128 and r['tasks']==[0,1,2,3,4]
        if w==32:order=r['order']
        assert order==r['order']
    rows=[]
    for w,l in ((32,12),(64,12),(64,6)):
        if l==6:
            if rows[-1]['ok']and max(rows[-1]['peak'])<77.5:break
            if not (deck(w,l,'smoke')/'cpu182.json').exists():cpu(w,l,'smoke')
        h=deck(w,l,'smoke')
        mark('probe',batch=w,layers=l,steps=12)
        rec=W/f'probe-{w}-{l}.json'
        if rec.is_file():
            r=read(rec);assert r['order']==order
        else:
            try:
                with maps174.lease(W/'smoke/active'/f'{w}-0',True):
                    r=profile(h,w,l)
            except Exception as exc:
                if w==32 or not memory_error(str(exc)):raise
                r=dict(ok=False,order=order,width=w,layers=l,error='out of memory')
                print(str(exc)[-420:],flush=True)
            write(rec,r)
        print('pilot',r,flush=True);rows.append(r)
    base=rows[0];assert base['ok']
    accept=[r for r in rows[1:]if r['ok'] and max(r['peak']+r['reserved'])<77.5 and r['windows_s']>=1.1*base['windows_s']]
    best=max(accept or [base],key=lambda r:r['windows_s'])
    write(W/'throughput.json',dict(trials=rows,width=best['width'],layers=best['layers']))
    mark('bench_done',batch=best['width'],layers=best['layers'],rate=best['windows_s'])
def training(mode):
    chosen=read(W/'throughput.json');w=chosen['width'];l=chosen['layers']
    home=W/mode;h=deck(w,l,mode)
    job=JOBS/('gar182-five'if mode=='joint'else'gar182-drawer')
    meta=read(home/'population.json')
    assert meta['drawer']=='pool604'and (mode=='single'or meta['episodes']>804)
    schedule=read(home/f'draws{w}.json');n=schedule['steps'];edges=schedule['edges']
    from budget182 import length
    from durable182 import recover
    assert n==length(mode) and edges[0]==0 and edges[-1]==n and all(z%500==0 for z in edges)
    def step():return recover(job,mode,h)
    if not job.exists():
        # Rebuild the formal deck once, after the shared prefill experiment and the final draw schedule.
        cpu(w,l,mode)
    assert read(h/'cpu182.json')['steps']==n
    for part,(lo,hi)in enumerate(zip(edges,edges[1:])):
        if step()>=hi:continue
        d=home/'active'/f'{w}-{part}'
        write(h/'active159.json',dict(part=part,map=str(d/'slots.npy')))
        spec=read(d/'map.json')
        while step()<hi:
            first=step();assert first>=lo
            while maps174.available()<spec['gib']+96 or shutil.disk_usage(JOBS).free<space182.MIN_DATA:
                mark('resource_wait',mode=mode,need=spec['gib']+96,at=first)
                if maps174.available()>=spec['gib']+96 and space182.room(mode,'data'):continue
                time.sleep(20)
            with maps174.lease(d)as x:
                try:
                    mark('prefill',mode=mode,part=part,batch=w,slots=x['slots'],host_gib=x['gib'],at=first,to=hi)
                    duration=launch(h,'fill')
                    with open(x['index'][0],'rb')as f:valid=f.read()[::33].count(1)
                    assert valid==x['slots'],(valid,x['slots'])
                    failures=0
                    while step()<hi:
                        first=step()
                        mark('train',mode=mode,part=part,steps=n,at=first,to=hi,batch=w,layers=l,fill_s=duration)
                        try:elapsed=launch(h,'run')
                        except RuntimeError as exc:
                            failures+=1
                            if not memory_error(str(exc))or failures>=3 or maps174.available()<96:raise
                            mark('resume_cached',mode=mode,part=part,at=step(),attempt=failures)
                            continue
                        assert step()==hi
                        logs=[read(job/f'train143-{i}.json')for i in (0,1)]
                        assert all(r['step']==hi and not r['cache']['conflicts']and not r['cache']['error']for r in logs)
                        write(home/f'completed{part}.json',dict(at=first,stop=hi,wall=elapsed,prefill=duration,hits=[r['cache']['warm_batches']for r in logs],
                               windows_s=(hi-first)*w/elapsed,reserved=[r['reserved']for r in logs]))
                except RuntimeError as exc:
                    if not memory_error(str(exc)):raise
                    mark('restore',mode=mode,part=part,at=step(),detail=str(exc)[-180:])
            if step()<hi:time.sleep(30)
    rec=read(job/'retention118.json')
    assert rec['latest']==n and len(set(rec['evaluation']))==3
    mark('trained',mode=mode,selected=rec['evaluation'])
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='smoke'and '--handoff'in sys.argv:
        while not all((A/f'pilot{k}/exit.json').exists()for k in (5,6)):
            if (A/'hold.train').exists():sys.exit(0)
            time.sleep(5)
    with (Q.parent/'owner.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert (M/'multi181/pause').exists()and not(A/'hold.train').exists()
        prev=read(Q)
        assert prev['stage']=='gar175_complete'or prev['stage'].startswith('gar182_')
        if not (W/'previous.json').exists():write(W/'previous.json',prev)
        idle()
        switch155.W=W;switch155.monitor('resource')
        try:
            if mode=='smoke':trial()
            elif mode in ('cache-mask','cache-proof'):
                from maskcheck182 import compare
                compare(paired=mode=='cache-proof')
            elif mode=='cache':
                from cold182 import compare
                compare()
            elif mode in ('joint','single'):training(mode)
            else:raise ValueError(mode)
        except Exception:
            mark('failure',mode=mode,error=traceback.format_exc()[-900:]);raise
