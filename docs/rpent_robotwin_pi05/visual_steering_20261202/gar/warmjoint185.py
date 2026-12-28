"""Take one X checkpoint handoff. Two isolated 12-update runs share one real prefix lease."""
from pathlib import Path
import json,os,time,sys,fcntl,statistics,subprocess,traceback
import switch128 as s
A,Y,H=s.A,s.Y,s.H
P=H/'pi185'
def probe():
    sys.path.insert(0,str(s.M/'pi185'))
    from joint_deck185 import D,W,J,B,PY,read,write,environment
    from pilot import maps174
    import shutil
    fg=read(A/'foreground.json')
    assert fg['name']=='pi185_warm' and fg['pid']==int(os.environ['X185_KEEPER'])==os.getppid()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5,6'
    assert read(P/'labels185.json')['keys']==617684 and read(P/'joint-probe.json')['step']==12
    assert read(D/'active159.json')==dict(part=0,map=str(J/'active/64-0/slots.npy'))
    work=D.with_name('trial185-hot-'+str(os.getpid()))
    work.mkdir()
    for k in list(D.glob('*.py')) + list(D.glob('*.json')):
        if k.name!='passed143.json':shutil.copyfile(k,work/k.name)
    with maps174.lease(J/'active/64-0',True):
        for mode in ['cold','warm']:
            env=dict(environment(),CUDA_VISIBLE_DEVICES='5,6',GAR185_LABELS_WARM='0',GAR185_LABELS_PARTIAL='0')
            env['PYTHONPATH']=env.get('PYTHONPATH','').replace(str(D),str(work))
            subprocess.run([PY,'-Bu',work/'train142.py','probe'],cwd=B,check=True,env=env)
            receipt=work/'passed143.json'
            receipt.rename(work/(mode+'.json'))
    write(P/'pair-warm.json',summarize(work))

def summarize(work):
    # Each new worker validates retained layers via the native path once.
    # This is independent of whether all prefix rows were already resident.
    results=[]
    prefix_keys=set()
    for mode in ['cold','warm']:
        doc=json.loads((work/(mode+'.json')).read_text())
        a,b=doc['rows']
        assert all(r['step']==12 and r['cache']['batches']==24 and r['aux185']['step']==12 for r in (a,b))
        times=[max(x,y)for x,y in zip(a['step_seconds'],b['step_seconds'])]
        sec=statistics.median(times[5:11])
        summary=dict(name=mode,batch=64,updates=12,peak=[r['allocated']for r in(a,b)],
            warm_batches=[r['cache']['warm_batches']for r in(a,b)],seconds=sec,windows_sec=64/sec,
            step_seconds=times,entries=[r['cache']['entries']for r in (a,b)],
            loss=[r['loss'] for r in(a,b)],trainable=a['trainable'])
        caches=[r['cache'] for r in (a,b)]
        assert all(not c['error'] and not c['conflicts'] and not c['peer_misses'] for c in caches)
        prefix_keys.update(c['prefix_key'] for c in caches)
        summary['initial']=[c['raw']['initial_entries'] for c in caches]
        summary['writes']=[c['raw']['rank_writes'] for c in caches]
        summary['first_hit']=[c['first_hit_step'] for c in caches]
        assert all(len(r['loss'])==len(r['step_seconds'])==12 for r in (a,b))
        results.append(summary)
    cold,hot=results
    assert len(prefix_keys)==1 and cold['initial']==cold['warm_batches']==[0,0]
    assert sum(cold['writes'])>0 and hot['initial']==hot['entries']==[sum(cold['writes'])]*2
    assert hot['writes']==[0,0] and hot['first_hit']==[1,1]
    assert hot['warm_batches']==[23,23]
    src=(work/'gar_prefix130.py').read_text()
    assert 'not available or verify' in src and '_retention_recorded' in src
    diff=max(abs(x-y)for ac,bc in zip(*(r['loss']for r in results))for x,y in zip(ac,bc))
    return dict(tests=results,peak_loss_difference=diff,native_first_microbatch=True)

def main():
    fg=s.read(A/'foreground.json')
    old=fg['pid'];src=Path('/proc',str(old))
    assert fg['name']=='x185_train' and s.read(s.Q)['pid']==old and s.done('probe')
    assert s.read(Y/'probe.json')['batch']==128 and src.stat().st_uid==os.getuid()
    assert not (P/'ready.json').exists() and not (P/'pair-warm.json').exists()
    assert (P/'joint-probe.json').is_file() and not any(A.glob('hold.*'))
    s.verify();s.receipts()
    pid=int((Y/'train.pid').read_text())
    cmd=Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0')
    assert str(s.X/'retained.py').encode() in cmd
    [fd]=[k for k in(src/'fd').iterdir() if os.readlink(k)=='/memfd:x185-prefix (deleted)']
    handle=os.open(fd,os.O_RDONLY)
    assert os.fstat(handle).st_size==718172*409600
    token='pi185-warm-'+str(os.getpid())
    marker=Y/'request-yield'
    with marker.open('x')as f:f.write(token)
    print('retained, awaiting X checkpoint',old,token,flush=True)
    while src.exists():
        assert s.read(A/'foreground.json')['pid']==old
        time.sleep(3)
    with (A/'foreground.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prev=s.read(A/'foreground.json')
        assert prev['pid']==s.read(s.Q)['pid']==old and prev['name']=='x185_yielded'
        step=s.read(Y/'run/latest.json')['step']
        assert step>0 and step==prev['step']==s.read(Y/'run/yielded.json')['step'] and step%500==0
        assert marker.read_text()==token and not any(A.glob('hold.*')) and not(A/'pause').exists()
        s.verify();s.idle()
        os.environ.update(X185_PREFIX=f'/proc/{os.getpid()}/fd/{handle}',X185_KEEPER=str(os.getpid()),X185_INODE=str(os.fstat(handle).st_ino))
        (A/'run182.pid').write_text(str(os.getpid()))
        s.save(A/'foreground.json',dict(name='handoff185',pid=os.getpid(),time=time.time()))
        marker.rename(Y/f'yielded-{step}-{token}')
        try:
            s.stage('pi185_warm',at=step)
            with s.exclusive():rc,msg=s.invoke('pi185_warm',Path(__file__).resolve(),['probe'],{})
            print(rc,msg[-400:],flush=True)
            s.save(P/'warm-attempt.json',dict(status=rc,x_step=step,time=time.time()))
            if (P/'ready.json').exists():
                s.stage('pi185_priority',at=step)
                return
            s.replace()
        except Exception:
            s.stage('error',message=traceback.format_exc()[-1000:])
            raise
if __name__=='__main__':
    if sys.argv[1:]==['probe']:probe()
    else:main()
