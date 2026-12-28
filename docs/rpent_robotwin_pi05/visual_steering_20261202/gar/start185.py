"""Take the next complete X B128 save for the full pi185 run. Reuse the existing foreground lease."""
from pathlib import Path
import os,sys,time,subprocess,fcntl,shutil,traceback,hashlib
import switch128 as s
A,Y,H=s.A,s.Y,s.H
sys.path.insert(0,str(s.M/'pi185'))
from production185 import D,J,P,B,PY,environment,read,write,job,durable185
import maps174, space182
from train182 import tail

def plan():
    s.receipts()
    s.verify()
    assert s.read(s.Q)['cards']==[5,6] and not any(A.glob('hold.*')) and not (A/'pause').exists()
    assert (s.M/'multi181/pause').is_file()
    spec=read(D/'production.json')
    assert spec['interim_eval']==[] and spec['keep']==[125000,112500] and spec['batch']==64
    for f,digest in spec['code'].items():assert hashlib.sha256((D/f).read_bytes()).hexdigest()==digest
    d=read(J/'draws64.json')
    assert d['draw_sha256']==spec['draws'] and d['max_gib']<=1000
    edges=d['edges']
    assert len(edges)==31 and edges[0]==0 and edges[-1]==125000
    assert read(P/'labels185.json')['keys']==617684 and read(P/'joint-probe.json')['step']==12
    assert not (H/'pi185/released-tail.json').exists()
    return edges

def progress():
    # Only called by the lease owner with no writer running.
    return durable185.recover(job,'joint',D)

def stage(phase,part,at,stop,**extra):
    s.stage('pi185_wait' if phase=='wait' else 'pi185_train',phase=phase,part=part,at=at,
            to=stop,batch=64,steps=125000,**extra)

def run(kind):
    s.owner()
    s.idle()
    start=time.time()
    log=P/(kind+'-production.log')
    with log.open('ab')as stream:
        off=stream.tell()
        p=subprocess.Popen([PY,'-Bu',D/'train142.py',kind],cwd=B,env=environment(),
                           stdout=stream,stderr=stream,stdin=subprocess.DEVNULL)
        (P/'production-child.pid').write_text(str(p.pid))
        rc=p.wait()
    if rc:
        paths=sorted((D/'trials' if kind=='fill' else job).glob('**/launches/*/driver.log'))
        msg=tail(log,min(log.stat().st_size-off,4000))
        if paths and paths[-1].stat().st_mtime>=start:msg+=tail(paths[-1],36000)
        print('exit',kind,rc,msg[-1400:],flush=True)
        if not s.transient(rc,msg):raise RuntimeError((kind,rc,msg[-590:]))
        return None
    s.idle()
    return time.time()-start

def train():
    edges=plan()
    n=0;last=-1
    target=P/'production'
    target.mkdir(exist_ok=True)
    for part,(lo,hi) in enumerate(zip(edges,edges[1:])):
        if progress()>=hi:continue
        path=J/'active'/f'64-{part}'
        meta=read(path/'map.json')
        assert (meta['lo'],meta['hi'])==(lo,hi)
        write(D/'active159.json',dict(part=part,map=str(path/'slots.npy')))
        while (start:=progress())<hi:
            assert lo<=start and start%500==0
            while maps174.available()<meta['gib']+96 or shutil.disk_usage(job.parent).free<space182.MIN_DATA:
                stage('wait',part,start,hi,need=meta['gib']+96,mem=maps174.available())
                time.sleep(25)
            with maps174.lease(path) as lease:
                stage('fill',part,start,hi,slots=meta['slots'],host_gib=meta['gib'])
                duration=run('fill')
                if duration is not None:
                    valid=Path(lease['index'][0]).read_bytes()[::33].count(1)
                    assert valid==meta['slots'],(valid,meta['slots'])
                    first=start
                    while first<hi:
                        stage('run',part,first,hi,valid=valid,fill_s=duration)
                        elapsed=run('run')
                        now=progress()
                        if elapsed is not None or now==hi:
                            assert now==hi
                            rows=[read(job/f'train143-{i}.json') for i in (0,1)]
                            assert all(r['step']==hi and not r['cache']['conflicts'] and not r['cache']['error'] for r in rows)
                            write(target/f'completed{part}.json',dict(at=first,stop=hi,wall=elapsed,prefill=duration,
                                   hits=[r['cache']['warm_batches']for r in rows],peak=[r['allocated']for r in rows]))
                            break
                        n,delay=s.wait_time(now,last,n);last=now
                        stage('retry',part,now,hi,wait=delay,tries=n)
                        if n>=3 or maps174.available()<96:break
                        time.sleep(delay)
                        first=now
            if progress()<hi:
                current=progress()
                n,delay=s.wait_time(current,last,n);last=current
                stage('retry_fill',part,current,hi,wait=delay,tries=n)
                time.sleep(delay)
    assert progress()==125000
    rec=read(job/'retention118.json')
    assert len(set(rec['evaluation']))==3
    write(target/'done.json',dict(steps=125000,windows=8000000,evaluation=rec['evaluation']))
    s.stage('pi185_trained',selected=rec['evaluation'])

def main():
    plan()
    fg=s.read(A/'foreground.json')
    old=fg['pid'];src=Path('/proc',str(old))
    assert fg['name']=='x185_train' and s.read(s.Q)['pid']==old and s.done('probe')
    assert s.read(Y/'probe.json')['batch']==128 and src.stat().st_uid==os.getuid()
    assert read(Y/'run/latest.json')['step']>=1000 and not job.exists()
    pid=int((Y/'train.pid').read_text())
    assert str(s.X/'retained.py').encode() in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0')
    [fd]=[k for k in(src/'fd').iterdir() if os.readlink(k)=='/memfd:x185-prefix (deleted)']
    handle=os.open(fd,os.O_RDONLY)
    assert os.fstat(handle).st_size==718172*409600
    token='pi185-main-'+str(os.getpid())
    marker=Y/'request-yield'
    with marker.open('x')as f:f.write(token)
    print('BOUNDARY_REQUEST',old,token,flush=True)
    while src.exists():
        assert s.read(A/'foreground.json')['pid']==old
        time.sleep(2)
    with (A/'foreground.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prev=s.read(A/'foreground.json')
        assert prev['pid']==s.read(s.Q)['pid']==old and prev['name']=='x185_yielded'
        ck=s.read(Y/'run/latest.json')
        step=ck['step']
        assert step==prev['step']==s.read(Y/'run/yielded.json')['step'] and step%500==0
        for key in ('step','optimizer'):assert (Y/f'run/{key}-{step:06d}.pt').stat().st_size==ck[key+'_bytes']
        assert marker.read_text()==token and not any(A.glob('hold.*')) and not (A/'pause').exists()
        s.idle()
        os.environ.update(X185_PREFIX=f'/proc/{os.getpid()}/fd/{handle}',X185_KEEPER=str(os.getpid()),X185_INODE=str(os.fstat(handle).st_ino))
        (A/'run182.pid').write_text(str(os.getpid()))
        s.save(A/'foreground.json',dict(name='handoff185',pid=os.getpid(),time=time.time()))
        marker.rename(Y/f'yielded-{step}-{token}')
        try:
            priority=read(A/'priority.json')
            priority.update(stage='pi185_train',modified=time.strftime('%m-%d %H:%M:%S'))
            priority['schedule'][0]='pi185 125000 B64, 30 segments, no midterm, save every 500'
            s.save(A/'priority.json',priority)
            s.stage('pi185_train',phase='take',x_step=step)
            with s.exclusive():train()
        except Exception:
            reason=traceback.format_exc()
            print(reason,flush=True)
            write(P/'production-error.json',dict(time=time.time(),detail=reason[-1300:]))
            s.stage('pi185_error',message=reason[-430:])
            s.idle()
        s.replace()
if __name__=='__main__':
    if sys.argv[1:]==['check']:print('ready',plan(),PY,B,job,space182.MIN_DATA)
    elif sys.argv[1:]==['take']:main()
    else:raise ValueError('check or take')
