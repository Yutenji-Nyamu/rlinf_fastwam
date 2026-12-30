"""Serial handoff 30 Dec. The retired wrapper has a preserved 21k checkpoint."""
from pathlib import Path
import os,signal,fcntl,sys,time,traceback
import runner187 as tr
from runner187 import T,R,A,H,owner,job,read,write
import queue187 as prev
def route():
    return [
        'pi187 fresh RT2 B64 step 0 to 125000 pool2981',
        'pi187 three checkpoints reactive 5x48 and follow, select top; autonomous+styles',
        'pi187 selected Astra 5x48 bounded review plus diagnostic panels',
        'pi182 180k Astra re-eval 5x48 bounded review plus same diagnostics',
        'hold X186 50k new budget10: fresh 240 Astra, reuse same baseline, 104 style remaining',
        'hold previous X186 onepass 124, pending 116, and other historical diagnostics',
        'remaining eligible queue','multi181 fallback only']
def paused():
    p=read(H/'astra187/v2/serial187/phase.json')
    assert p['counts']=={'pi':[206,240],'x':[90,124]} and len(p['remainder'])==116
    for pid,ino,script in [(3542389,2043917444,'launch187.py'),(4083864,2045759264,'ahead187.py')]:
        f=Path('/proc')/str(pid)
        assert f.stat().st_uid==os.getuid() and f.stat().st_ino==ino and (f/'stat').read_text().split()[2]=='T'
        assert os.fsencode(script) in (f/'cmdline').read_bytes().split(b'\0')
def takeover():
    paused()
    wait=prev.alive(4045703,R/'queue187.py',1,2045677723)
    assert (wait/'wchan').read_text().strip()=='locks_lock_inode_wait'
    assert (wait/'task'/wait.name/'children').read_text().strip()==''
    assert read(T/'queued.json')['pid']==int(wait.name)
    assert read(A/'foreground.json')['pid']==273155
    assert read(owner.Q)['cards']==[5,6] and read(owner.Q)['order']==read(A/'priority.json')['schedule']
    assert not any(A.glob('hold.*')) and not (A/'pause').exists()
    tr.audit()
    owner.idle()
    holders=prev.frozen()
    assert [p.name for p in holders]==['273155','911514','872297']
    # Leave the old X dispatcher stopped. It holds no foreground or GPU lease.
    use=[wait,holders[0],holders[-1]]
    identities=[(p,p.stat().st_ino)for p in use]
    assert wait.stat().st_ino==2045677723 and prev.frozen()==holders
    write(T/'before-first.json',dict(queue=read(T/'queued.json'),front=read(A/'priority.json'),prior=read(owner.Q)))
    for f,i in identities:
        assert f.stat().st_uid==os.getuid() and f.stat().st_ino==i
        os.kill(int(f.name),signal.SIGKILL if f==holders[-1] else signal.SIGTERM)
    for _ in range(120):
        if not any(p.exists() for p in use):break
        time.sleep(.25)
    assert not any(p.exists()for p in use)
    write(T/'handoff.json',dict(pid=os.getpid(),time=time.time(),x_completed=False,protected_at=21000,serial=True))
def run(first):
    tr.bind()
    with (R/'serial-front.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if first:takeover()
        else:paused();tr.plan()
        with (A/'foreground.lock').open('a+')as fg:
            fcntl.flock(fg,fcntl.LOCK_EX|fcntl.LOCK_NB)
            owner.idle()
            (A/'run182.pid').write_text(str(os.getpid()))
            owner.save(A/'foreground.json',dict(name='front187',pid=os.getpid(),time=time.time()))
            def order(offset):
                order=route()[offset:]
                owner.save(A/'priority.json',dict(read(A/'priority.json'),stage='pi187-front',schedule=order))
                write(T/'queued.json',dict(state=order[0],order=order,pid=os.getpid(),submitted=time.time()))
            order(0)
            owner.stage('pi187_prepare',resume=not first)
            try:
                with owner.exclusive():
                    if first:write(T/'entered.json',dict(time=time.time(),pid=os.getpid(),step=0))
                    tr.base.train()
                    order(1)
                    owner.stage('pi187_eval',checkpoints=tr.panel.candidates(),size=48)
                    while True:
                        try:
                            tr.panel.evaluate(48)
                            break
                        except Exception as err:
                            if not owner.transient(1,str(err)):raise
                            owner.idle()
                            time.sleep(30)
                    final=read(tr.panel.OUT/'done48.json')
                    assert final['rollouts']==1680
                    for n in (2,3):
                        order(n)
                        owner.stage('pi187_astra',selected=final['selected'] if n==2 else 180000,panel=n)
                        import subprocess
                        subprocess.run([sys.executable,'-Bu',R/'suite187.py',str(n),str(final['selected'])],cwd=R,check=True)
                        owner.idle()
                    order(4)
                    owner.stage('pi187_hold_x',completed=True)
            except BaseException:
                write(T/'error187.json',dict(time=time.time(),detail=traceback.format_exc()[-2200:]))
                owner.stage('pi187_attention',error=traceback.format_exc()[-250:])
                raise
if __name__=='__main__':
    assert sys.argv[1:] in (['first'],['resume'])
    run(sys.argv[1]=='first')
