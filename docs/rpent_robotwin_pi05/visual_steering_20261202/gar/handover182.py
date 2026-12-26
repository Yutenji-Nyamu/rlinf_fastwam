"""One-time 15k -> 200k handoff after an already-running camera pass. No GPU or frame interrupts."""
from pathlib import Path
import os, sys, time, fcntl, json, subprocess
from budget182 import JOINT, SINGLE
A=Path(__file__).resolve().parent
D=A.parent/'multi181'
Q=A.parents[3]/'queue.json'
H=A.parents[1]/'handoff182'
P=A/'priority.json'
STOP=A/'hold.pipeline'
def read(path):return json.loads(path.read_bytes())
def atomic(path,row):
    tmp=path.with_suffix('.transition')
    tmp.write_text(json.dumps(row,ensure_ascii=False))
    tmp.replace(path)
def mark(step,**kw):
    row=dict(step=step,at=time.strftime('%m-%d %H:%M:%S'),pid=os.getpid(),joint=JOINT,single=SINGLE,**kw)
    print(row,flush=True)
    atomic(A/'transition200.json',row)
def plan(s):
    expected='5-task 15000 train'
    assert s.count(expected)==1 and s[-1].startswith('multi181 50x192')
    return [f'5-task {JOINT} train'if x==expected else x for x in s]
def check_pid(n,name):
    path=Path('/proc')/str(n)/'cmdline'
    try:return path.stat().st_uid==os.getuid()and str(A/name).encode() in path.read_bytes().split(b'\0')
    except FileNotFoundError:return False
def spawn(log,script,*args):
    with (A/(log+'.log')).open('ab')as out:
        p=subprocess.Popen([sys.executable,'-Bu',str(A/script),*args],cwd=A,start_new_session=True,
           stdout=out,stderr=out,stdin=subprocess.DEVNULL,
           env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    (A/(log+'.pid')).write_text(str(p.pid))
    return p
def activate(old,back,photo):
    assert not STOP.exists() and not (A/'hold.frames').exists()
    assert not(H/'joint/draws32.json').exists()and not(A/'recorded.json').exists()
    assert check_pid(old,'pipeline182.py')and check_pid(back,'tail182.py')and check_pid(photo,'shoot182.py')
    first=read(A/'foreground.json')
    assert first['pid']==old and first['name']=='shoot' and read(A/'tail.json')['pid']==back
    state=read(Q);p=read(P)
    assert state['stage']=='gar182_shoot' and state['pid']==old and state['order']==p['schedule']
    assert read(D/'current.json')['phase']=='paused'
    pause=(D/'pause').stat()
    p['schedule']=state['order']=plan(state['order'])
    token=f'stepchange-{time.time_ns()}'
    with STOP.open('x')as f:f.write(token)
    atomic(P,p);atomic(Q,state)
    assert read(Q)['order']==read(P)['schedule']
    mark('waiting_shoot',controller=old,worker=photo,tail=back)
    # The old leader and the original tail finish in this order. They do not own the cameras after sealing.
    with (A/'tail.lock').open('a+')as tf:
        fcntl.flock(tf,fcntl.LOCK_EX)
    with (A/'foreground.lock').open('a+')as fg:
        fcntl.flock(fg,fcntl.LOCK_EX)
        assert read(A/'tail.json')['phase']=='held'
        assert read(A/'foreground.json')['pid']==old and read(A/'foreground.json')['name']=='error'
        assert 'InterruptedError: pool_joint' in read(A/'foreground.json')['message']
        assert read(A/'recorded.json')['pool']=='study.json'and read(A/'sealed.json')['episodes']==1909
        assert not (H/'joint/draws32.json').exists()
        assert STOP.read_text()==token and (D/'pause').is_file()
        latest=(D/'pause').stat()
        assert (pause.st_ino,pause.st_mtime_ns)==(latest.st_ino,latest.st_mtime_ns)
        assert read(D/'current.json')['phase']=='paused' and read(Q)['order']==p['schedule']
        STOP.unlink()
    lead=spawn('run182','pipeline182.py')
    for _ in range(120):
        assert lead.poll()is None
        f=read(A/'foreground.json')
        if f['pid']==lead.pid and f['name']=='pool_joint':break
        time.sleep(1)
    else:raise RuntimeError('handoff not claimed')
    end=spawn('tail','tail182.py','join')
    for _ in range(30):
        assert lead.poll()is None and end.poll()is None
        if read(A/'tail.json')['pid']==end.pid:break
        time.sleep(1)
    else:raise RuntimeError('tail not claimed')
    mark('active',controller=lead.pid,tail=end.pid)
if __name__=='__main__':
    if sys.argv[1]=='check':
        assert plan(read(P)['schedule'])[1]==f'5-task {JOINT} train'
        assert Q.is_file()and read(Q)['order']==read(P)['schedule']
        print(JOINT,SINGLE)
    elif sys.argv[1]=='stage':
        with (A/'budget.lock').open('a+')as guard:
            fcntl.flock(guard,fcntl.LOCK_NB|fcntl.LOCK_EX)
            activate(*map(int,sys.argv[2:]))
    else:raise ValueError('check or stage')
