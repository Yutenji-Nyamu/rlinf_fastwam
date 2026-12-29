"""X first, within the existing owner's exclusive GPU 5,6 reservation.
Pause only the CPU fill launcher waiting on its native X child. Never signal a worker.
"""
from pathlib import Path
import os,sys,json,time,signal,subprocess,traceback,hashlib,fcntl
X=Path(__file__).resolve().parent
M=X.parent
A=M/'five182'
H=M.parent/'handoff182'
P=H/'pi185'
Z=H/'x186'
N=H/'native186'
sys.path[:0]=[str(A),str(M)]
import switch128 as s
from switch128 import save,read
D=M.parent/'main185-joint-64-12'
J=s.JOBS/'gar185-five'

def note(phase,**kw):
    st=dict(phase=phase,pid=os.getpid(),time=time.time(),local=time.strftime('%m-%d %H:%M:%S'),**kw)
    save(Z/'current.json',st)
    with (Z/'history.jsonl').open('a') as f:print(json.dumps(st),file=f)
    print(st,flush=True)


def proc(pid,script,ppid):
    base=Path('/proc',str(pid))
    assert base.stat().st_uid==os.getuid()
    assert os.fsencode(script) in (base/'cmdline').read_bytes().split(b'\0')
    assert int((base/'status').read_text().split('PPid:')[1].split()[0])==ppid
    return base


def take():
    f=read(A/'foreground.json')
    old=f['pid']
    assert f['name']=='pi185_train' and f['phase']=='fill' and f['at']==21000
    assert old==int((A/'run182.pid').read_text())==read(s.Q)['pid']==read(N/'queue.json')['owner']
    assert read(J/'retention118.json')['latest']==read(J/'checkpoints/global_step_21000/size_complete.json')['step']==21000
    assert not any(A.glob('hold.*')) and not (A/'pause').exists()
    parent=proc(old,A/'start185.py',1)
    pid=int((P/'production-child.pid').read_text())
    child=proc(pid,D/'train142.py',old)
    assert (child/'cmdline').read_bytes().split(b'\0')[-2]==b'fill'
    [active]=map(int,(child/'task'/str(pid)/'children').read_text().split())
    native=proc(active,M/'native186/native_panel186.py',pid)
    assert (child/'wchan').read_text().strip()=='do_wait'
    assert (parent/'wchan').read_text().strip()=='do_wait'
    assert read(Y/'run/latest.json')['step']==12000 and read(Z/'prepared.json')['batch']==256
    assert not (P/'locked186-start.json').exists()
    assert (P/'locked186-schedule.json').exists()
    [slot]=[x for x in (parent/'fd').iterdir() if os.readlink(x)=='/memfd:x185-prefix (deleted)']
    assert slot.stat().st_size==718172*409600
    plan=read(A/'priority.json')
    q=read(s.Q)
    assert plan['schedule']==q['order'] and q['cards']==[5,6]
    assert not (Z/'lease.json').exists()
    save(Z/'before.json',dict(old=plan,queue=q))
    (P/'locked186-schedule.json').rename(P/'locked186-withdrawn.json')
    plan['schedule']=['native186 X-VLA five x 48 continuous to completion','x186 baseline and prefetch joint probe B256',
          'x186 fresh from RT2 B256 30000 and eval','pi185 resume from 21000 to 125000 B64',
          'pi185 final 5 x 48 + follow','remaining eligible queue','multi181 fallback only']
    plan.update(modified=time.strftime('%m-%d %H:%M:%S'),stage='native186')
    save(A/'priority.json',plan)
    save(s.Q,dict(q,order=plan['schedule']))
    stamp=dict(owner=old,wrapper=pid,child=active,wrapper_inode=child.stat().st_ino,
        panel_inode=native.stat().st_ino,slot=str(slot),ino=slot.stat().st_ino)
    assert read(A/'foreground.json')==f and native.exists()
    save(Z/'lease.json',stamp)
    # The native evaluator holds all of its own simulation processes. Its parent
    # is waiting in waitpid. Only that parent is paused until our extension ends.
    os.kill(pid,signal.SIGSTOP)
    time.sleep(.25)
    assert 'T (stopped)' in (child/'status').read_text()
    return stamp


def guard(st):
    ca=proc(st['wrapper'],D/'train142.py',st['owner'])
    assert ca.stat().st_ino==st['wrapper_inode'] and 'T (stopped)' in (ca/'status').read_text()
    assert read(A/'foreground.json')['pid']==read(s.Q)['pid']==st['owner']
    assert (M/'multi181/pause').exists() and not any(A.glob('hold.*'))
    assert not (A/'pause').exists()


def execute(st,mode,cmd,extra=None):
    guard(st)
    s.idle()
    env=dict(os.environ,PYTHONPATH='',CUDA_VISIBLE_DEVICES='5,6',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',X185_PREFIX=st['slot'],X185_KEEPER=str(st['owner']),
             X185_INODE=str(st['ino']),X186_EXTERNAL_PIN='1',GAR185_HOME=str(H),
             GAR185_LABELS=str(Path('/data2')/Path.home().name/'gar183/omni185-fp16'))
    env.update(extra or {})
    with (Z/(mode+'.log')).open('ab') as log:
        ch=subprocess.Popen([sys.executable,'-Bu',*cmd],env=env,cwd=cmd[0].parent,stdin=subprocess.DEVNULL,
                            stdout=log,stderr=log)
        note(mode,worker=ch.pid)
        rc=ch.wait()
    if rc:raise RuntimeError((mode,rc))
    s.idle()


def run(st):
    guard(st)
    native=Path('/proc',str(st['child']))
    note('native-inherited',parent=st['owner'],child=st['child'])
    while native.exists() and native.stat().st_ino==st['panel_inode'] and 'Z (zombie)' not in (native/'status').read_text():
        time.sleep(2)
    if not (N/'done.json').exists():
        execute(st,'native-continuation',[X/'continue186.py'])
    assert read(N/'done.json')['rollouts']==240
    note('native-complete')
    for i in range(60):
        if (Z/'ready.json').exists():break
        time.sleep(5)
    release=read(Z/'ready.json')
    for name,sha in release.items():
        assert hashlib.sha256((X/name).read_bytes()).hexdigest()==sha,name
    execute(st,'job',[X/'job186.py'])
    assert (Z/'run/done.json').exists() and (Z/'eval/done186.json').exists()
    note('x186-complete')


Y=H/'x185b128'
if __name__=='__main__':
    with (Z/'extension.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        st=take()
        try:
            run(st)
        except Exception:
            traceback.print_exc()
            note('check-error',message=traceback.format_exc()[-650:])
        finally:
            c=proc(st['wrapper'],D/'train142.py',st['owner'])
            assert c.stat().st_ino==st['wrapper_inode']
            os.kill(st['wrapper'],signal.SIGCONT)
            save(Z/'returned.json',dict(at=time.time(),step=21000))
