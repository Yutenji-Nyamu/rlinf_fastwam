"""Two-card single-checkpoint pool. Reuse renderer and process, create a fresh environment per seed."""
from lanes187 import *
import traceback,gc
def resident(manifest):
    info=w.read(Path(manifest))
    sys.path[:0]=[str(M/'five182'),str(M/'xlong186/evalext')]
    from vulkan182 import init_sapien
    init_sapien(Path(manifest).parent)
    import onepass187
    for k in info['keys']:
        d=Path(manifest).parent/k
        d.mkdir(exist_ok=True)
        (d/'arrival').touch()
        try:
            if info['mode']=='budget':
                import bounded187 as core
            else:core=onepass187
            core.run(k,Path(info['spool']))
        except Exception:
            traceback.print_exc()
            (d/'aborted').touch()
            break
        finally:gc.collect()
def run_batch(label,keys,n=10,mode='replay'):
    assert all(k.endswith('-pi') for k in keys)and len(keys)==len(set(keys)) and n%2==0
    assert w.CARDS==(5,6) and all(w.ready(58200+i)for i in (5,6))
    path=U/label;path.mkdir()
    refs,left=select()
    if mode=='formal':assert set(keys)<=set(left)
    elif mode=='replay':
        assert set(keys)<=refs.keys()and label.startswith('lanes')
    else:assert mode=='budget'
    spool=V/('spool' if mode=='replay'else 'spoolpi187')
    if mode!='replay':assert launch.online(spool,('pi',))
    for k in keys:assert k in set(left)|set(refs)
    jobs=[];slots={};t0=time.time()
    samples=[];prior=0
    print(now(),label,keys,flush=True)
    for i in range(min(n,len(keys))):
        c=5+i%2
        kk=keys[i::n];cfg=w.environment(c)
        cfg.update(SIM_TWIN_TASK=w.TASKS[int(kk[0][0])],X185_SOCKET='',
               SOLVER_CACHE_VERIFIED=str(ev.M.parents[2]/'solver-cache-verified.json'),ASTRA187_LEDGER='serial187/'+label)
        cfg['PYTHONPATH']+=os.pathsep+str(ev.M/'multi181')
        file=path/f'group{i}.json'
        w.save(file,dict(keys=kk,spool=str(spool),mode=mode,card=c))
        proc=w.launch(True,[w.AP,'-Bu',Path(__file__).resolve(),'client',file],cfg,path/f'group{i}.log')
        jobs.append(proc)
        for j,k in enumerate(kk):slots[k]=(i,c,j)
    done={}
    while True:
        live=[(i,pr.pid)for i,pr in enumerate(jobs) if pr.poll() is None]
        for k in keys:
            if k in done:continue
            d=path/k;res=d/'result.json'
            if not res.is_file():continue
            r=w.read(res)
            i,c,j=slots[k];t=(d/'arrival').stat().st_mtime if j else t0
            item=dict(key=k,gpu=c,order=j,success=r['success'],steps=r['steps'],calls=r['calls'],boot=round((d/'frame-000.json').stat().st_mtime-t,3),
                      elapsed=round(res.stat().st_mtime-t,3),wait=round(sum(a['wall']-a['latency']for a in r['history']),2),
                      astra=round(sum(a['answer']['seconds']for a in r['history']if not a['cached']),2))
            if mode=='replay':
                old=w.read(refs[k]/'result.json')
                item.update(inputs=[v['input']for v in old['history']]==[v['input']for v in r['history']],score=old['success']==r['success'])
                with np.load(refs[k]/'executed.npz')as a,np.load(d/'executed.npz')as b:
                    item['exact']=all(np.array_equal(a[f],b[f])for f in ('commands','states','world'))
            done[k]=item
            print(now(),item,flush=True)
        if time.time()-prior>3 or not live:
            prior=time.time()
            try:samples.append(dict(at=round(prior-t0,2),**memory()))
            except subprocess.TimeoutExpired:pass
            w.save(path/'status.json',dict(active=dict(live),start=t0,pending=len(keys)-len(done),completed=list(done.values()),samples=samples))
        if not live:break
        time.sleep(.35)
    elapsed=time.time()-t0
    data=list(done.values())
    med=lambda f:round(stat.median(f),3)if f else None
    t=dict(episode_count=len(keys),workers=n,finished=len(data),wall=round(elapsed,2),per_hour=round(len(data)*3600/elapsed,1),
            gpu_peak_mib=[max(r[k][0]for r in samples) for k in ['5','6']],mean_util=[round(stat.mean(r[k][1]for r in samples),1)for k in ['5','6']],available_min_gib=round(min(r['avail']for r in samples)/1024,1),
            host_delta_gib=round((samples[0]['avail']-min(r['avail']for r in samples))/1024,1),success=sum(r['success']for r in data),
            cold=med([r['boot']for r in data if not r['order']]),warm=med([r['boot']for r in data if r['order']]),wait=med([r['wait']for r in data]),
            inputs=sum(r.get('inputs',False)for r in data),scores=sum(r.get('score',False)for r in data),exact=sum(r.get('exact',False)for r in data))
    w.save(path/'totals.json',t);print(now(),label,t,flush=True)
    return t
def merge(label):
    folder=U/label
    rev=select()[1]
    for res in sorted(folder.glob('*-pi/result.json')):
        k=res.parent.name
        r=w.read(res)
        assert r['protocol']=='onepass187' and k in rev and len(r['history'])==r['calls']==(r['steps']+159)//160
        assert r['revision']==next(x['ckpt']for x in w.read(A/'bank.json')if x['policy']=='pi')
        dest=V/'live'/k
        if dest.exists():
            assert not (dest/'result.json').exists() and not dest.is_symlink()
            dest.rename(folder/('prior-'+k))
        res.parent.rename(dest)
    subprocess.check_call([sys.executable,str(R/'audit187.py')])
if __name__=='__main__':
    if sys.argv[1]=='client':
        try:resident(sys.argv[2])
        except BaseException:traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    if sys.argv[1]=='compare':
        while not (U/'lanes12/totals.json').is_file():time.sleep(2)
        z=run_batch('lanes10resident',w.read(U/'test-keys.json'),10)
        if z['exact']==z['scores']==z['inputs']==24 and z['wall']<min(w.read(U/('lanes'+a)/'totals.json')['wall']for a in ['12','24']):
            keys=select()[1]
            if keys:
                run_batch('formal10',keys,10,'formal')
                merge('formal10')
