"""Replay the same 24 completed pi episodes at multiple concurrency levels. No new paid calls during replay."""
from dualpi187 import *
import statistics as stat, numpy as np, contextlib, hashlib, collections
def select(side='pi'):
    panel=w.read(A/'bank.json')
    wanted=[f"{r['t']}-{r['seed']}-{side}"for r in panel if r['policy']==side]
    assert len(wanted)==len(set(wanted))==240
    have={}
    for kind in ['live','matched187','ahead187']:
        for d in (V/kind).glob('*-'+side+'/result.json'):
            row=w.read(d)
            if row.get('protocol')!='onepass187':continue
            assert d.parent.name in wanted and d.parent.name not in have
            have[d.parent.name]=d.parent
    return have,[k for k in wanted if k not in have]
def sim(key,card,label):
    cfg=w.environment(card)
    t=int(key[0])
    cfg.update(SIM_TWIN_TASK=w.TASKS[t],X185_SOCKET=os.environ.get('X185_SOCKET',''),
               SOLVER_CACHE_VERIFIED=str(ev.M.parents[2]/'solver-cache-verified.json'),
               ASTRA187_LEDGER='serial187/'+label)
    cfg['PYTHONPATH']+=os.pathsep+str(ev.M/'multi181')
    entry=A/'onepass187.py'
    return w.launch(True,[w.AP,'-Bu',entry,key,V/'spool'],cfg,U/label/(key+'.log'))
def memory():
    data={}
    for r in subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],timeout=15,text=True).splitlines():
        c,mem,gpu=map(int,r.split(','));data[str(c)]=[mem,gpu]
    data['avail']=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])//1024
    return data
def trial(keys,workers,label,official=False,side='pi'):
    assert len(set(keys))==len(keys) and w.CARDS==(5,6)
    path=U/label;path.mkdir(exist_ok=True)
    if not official:
        refs,_=select(side)
        for k in keys:
            for row in w.read(refs[k]/'result.json')['history']:
                assert (V/'spool'/(k+'.'+row['input']+'.answer')).is_file()
    jobs={};todo=collections.deque(keys);completed=[];samples=[];prior=0
    tic=time.time();pend=0
    print(now(),label,keys,flush=True)
    while todo or jobs:
        for k,(pr,c,ts)in list(jobs.items()):
            if pr.poll() is None:continue
            res=path/k/'result.json';ok=res.is_file()and pr.returncode==0
            record=dict(key=k,gpu=c,elapsed=round(time.time()-ts,3),rc=pr.returncode,ok=ok)
            if ok:
                row=w.read(res)
                frame=res.with_name('frame-000.json')
                record.update(boot=round(frame.stat().st_mtime-ts,2),calls=row['calls'],success=row['success'],steps=row['steps'],
                              wait=round(sum(j['wall']-j['latency']for j in row['history']),2),
                              astra=round(sum(j['answer']['seconds']for j in row['history']if not j['cached']),2))
                if not official:
                    old=w.read(refs[k]/'result.json')
                    record.update(inputs=[j['input']for j in row['history']]==[j['input']for j in old['history']],
                       score=old['success']==row['success'],oldsteps=old['steps'])
                    with np.load(refs[k]/'executed.npz')as u,np.load(res.with_name('executed.npz'))as v:
                        record['same']={k2:np.array_equal(u[k2],v[k2])for k2 in ['commands','states','world']}
            completed.append(record);del jobs[k]
            print(now(),label,k,pr.returncode,record['elapsed'],flush=True)
        while todo and len(jobs)<workers:
            c=min([5,6],key=lambda c:sum(r[1]==c for r in jobs.values()))
            key=todo.popleft()
            ts=time.time()
            jobs[key]=sim(key,c,label),c,ts
        if time.time()-prior>3 or not jobs:
            prior=time.time()
            try:samples.append(dict(at=round(prior-tic,2),**memory()))
            except subprocess.TimeoutExpired:pass
            w.save(path/'status.json',dict(time=prior,start=tic,active={k:[v[0].pid,v[1]]for k,v in jobs.items()},pending=len(todo),completed=completed,samples=samples))
        if jobs:time.sleep(.32)
    wall=time.time()-tic
    good=[r for r in completed if r['ok']]
    stats=dict(episode_count=len(keys),workers=workers,finished=len(good),wall=round(wall,2),per_hour=round(len(good)*3600/wall,1),
            gpu_peak_mib=[max(r[k][0]for r in samples) for k in ['5','6']],mean_util=[round(stat.mean(r[k][1]for r in samples),1)for k in ['5','6']],available_min_gib=round(min(r['avail']for r in samples)/1024,1),
            host_delta_gib=round((samples[0]['avail']-min(r['avail']for r in samples))/1024,1),
            boot=stat.median(r['boot']for r in good)if good else None,success=sum(r['success']for r in good),
            inputs=sum(r.get('inputs',False) for r in good),scores=sum(r.get('score',False)for r in good),
            exact=sum(all(r.get('same',dict(a=False)).values())for r in good))
    w.save(path/'totals.json',stats);print(now(),label,stats,flush=True)
    return stats
if __name__=='__main__':
    os.environ.setdefault('GAR185_HOME',str(H/'poolplus186/full'))
    for _ in range(240):
        if all(w.ready(58200+i)for i in (5,6)):break
        time.sleep(1)
    assert all(w.ready(58200+i)for i in (5,6))
    have,_=select()
    keys=[]
    for i in range(5):
        rows=[k for k in have if int(k[0])==i]
        rows.sort(key=lambda k:(w.read(have[k]/'result.json')['steps'],k))
        keys.extend(rows[round(j*(len(rows)-1)/(3 if i==4 else 4))]for j in range(4 if i==4 else 5))
    keys.sort(key=lambda k:-w.read(have[k]/'result.json')['steps'])
    w.save(U/'test-keys.json',keys)
    for n in [24,12]:
        res=trial(keys,n,'lanes'+str(n))
        if res['finished']<10:break
