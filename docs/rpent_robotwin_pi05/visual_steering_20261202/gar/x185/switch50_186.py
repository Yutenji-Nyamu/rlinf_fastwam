"""Extend X186 at a completed update. Retain the exact original shared Florence cache."""
from pathlib import Path
import fcntl, os, sys, signal, time
import plusrun186 as old
from dispatch186 import A, H, proc, read, save, s, Z
L=Path(__file__).resolve().parent
S=L.parent/'xplus186'
out=old.out
run=out/'run'
curve=out/'curve50.json'

def reserve():
    old.check()
    assert read(out/'prepared50.json')['parent_30k']==read(run/'latest.json')['draws']
    current=read(Z/'current.json')
    assert current['phase']=='poolplus-train' and current['root']==str(out)
    controller=proc(current['pid'],S/'plusrun186.py',1)
    [pid]=[int(v) for v in (controller/'task'/str(current['pid'])/'children').read_text().split()]
    process=proc(pid,S/'train185.py',current['pid'])
    [slot]=[f for f in (process/'fd').iterdir() if os.readlink(f)=='/memfd:x185-prefix (deleted)']
    fd=os.open(slot,os.O_RDONLY)
    key=os.fstat(fd)
    assert key.st_size==750639*409600 and key.st_blocks*512>=key.st_size
    assert key.st_ino==slot.stat().st_ino and key.st_uid==os.getuid()
    for rank in (0,1):
        info=read(out/f'prefix-train-{rank}.json')
        assert info['keys']==750639 and info['token']['draws']==read(out/'prepared.json')['draws']
    assert read(out/'choice.json')['loader']=='prefetch'
    print('retained',key.st_ino,key.st_size,flush=True)
    return controller,dict(pid=os.getpid(),fd=fd,inode=key.st_ino,bytes=key.st_size)

def handoff():
    controller,info=reserve()
    flag=out/'request-yield'
    assert not curve.exists() and not (run/'done.json').exists()
    with flag.open('x') as f:print('extend-50k',file=f)
    while controller.exists() and 'Z (zombie)' not in (controller/'status').read_text():
        time.sleep(1)
    y=read(run/'yielded.json')
    k=read(run/'latest.json')
    assert y['exit']==75 and y['step']==k['step'] and k['step']%250==0
    for kind in ('step','optimizer'):
        f=run/('%s-%06d.pt'%(kind,k['step']))
        assert f.stat().st_size==k[kind+'_bytes']
        copy=out/'extension-base'
        copy.mkdir(exist_ok=True)
        os.link(f,copy/f.name)
    save(copy/'latest.json',k)
    save(curve,dict(info,at=k['step'],next=k['step']+1,terminal=50000,time=time.time()))
    flag.rename(out/'handoff50.request')
    print('handoff',y['step'],flush=True)

def proceed():
    with (Z/'restart186.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        old.check()
        os.environ.update(CUDA_VISIBLE_DEVICES='5,6',X186_POOLSET='full',
            X186_EXTERNAL_PIN='1',X186_SEM_RATE='0.5',X185_LOADER='prefetch',
            OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',
            GAR185_HOME=str(out.parent),GAR185_LABELS=str(Path.home()/'gar183/poolplus186/full'))
        j=old.job
        assert Path(j.__file__).resolve().parent==L
        j.Z,j.X=out,L
        s.idle=old.idle
        plan,q=read(A/'priority.json'),read(s.Q)
        assert plan['schedule']==q['order'] and q['cards']==[5,6]
        schedule=['X186 B256 50000 (warm continuation)',
            'X186 50k paired 5x48 reactive + autonomous, fixed follow 778/3215 in parallel',
            'X186 50k three extra styles 5x48 each']+plan['schedule'][3:]
        save(A/'priority.json',dict(plan,schedule=schedule,modified=time.strftime('%m-%d %H:%M:%S'),stage='x186-50k'))
        save(s.Q,dict(q,order=schedule))
        old.progress('train-50k',start=read(curve)['at'],planned=50000,loader='prefetch',relative=.75,space=.30)
        log=j.log
        def both(stage,**kw):
            log(stage,**kw)
            if stage=='evaluation':old.progress('evaluation-50k',planned=1200,follow=3215)
        j.log=both
        j.main()
        done=read(out/'eval/done186.json')
        assert done['step']==50000 and done['rollouts']==1200 and done['outputs']==3215 and done['groups']==778
        old.check()
        os.kill(old.meta['pid'],signal.SIGCONT)
        for _ in range(60):
            if (Z/'returned.json').exists():break
            time.sleep(1)
        assert (Z/'returned.json').exists()
        old.progress('completed-50k',rollouts=1200,groups=778,outputs=3215)

if __name__=='__main__':
    with (L/'extend.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1:]==['audit']:
            reserve()
            import eval185
            assert eval185.OUT==out and (eval185.w.D/'pause').is_file()
            print(eval185.stage().keys(),read(run/'latest.json')['step'])
        elif sys.argv[1:]==['switch']:
            handoff()
            proceed()
        elif sys.argv[1:]==['resume'] and curve.is_file():
            proceed()
        else:raise ValueError(sys.argv[1:])
