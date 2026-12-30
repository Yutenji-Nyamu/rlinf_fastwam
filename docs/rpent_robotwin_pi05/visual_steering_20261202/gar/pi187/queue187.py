"""Replace only the pi185 continuation. All earlier evaluations use the running X scheduler."""
from pathlib import Path
import signal,fcntl,inspect,hashlib,json,os,sys,subprocess,time
R=Path(__file__).resolve().parent
M=R.parent
L=M/'xlong186'
B=L/'checks187'
sys.path.insert(0,str(B))
import schedule187 as prev
from schedule187 import current,A,read,save,s,H
T=H/'pi187'
targets=['pi187 fresh from original RT2 step 0 to 125000 B64 pool 2981',
         'pi187 3 checkpoints 5x48 reactive + fixed follow then best autonomous and styles']
oldnames=['pi185 resume from 21000 to 125000 B64','pi185 final 5 x 48 + follow']
def alive(pid,entry,parent,ino):
    d=Path('/proc')/str(pid)
    assert d.stat().st_ino==ino and d.stat().st_uid==os.getuid()
    assert os.fsencode(entry) in (d/'cmdline').read_bytes().split(b'\0')
    assert int((d/'status').read_text().split('PPid:')[1].split()[0])==parent
    return d
def frozen():
    current.old.check()
    lease=current.old.lease; meta=current.old.meta
    launcher=alive(meta['pid'],M/'x186/dispatch186.py',1,meta['inode'])
    boss=alive(lease['owner'],A/'start185.py',1,1950950053)
    child=alive(lease['wrapper'],H.parent/'main185-joint-64-12/train142.py',lease['owner'],lease['wrapper_inode'])
    assert (boss/'wchan').read_text().strip()=='do_wait'
    assert (boss/'task'/boss.name/'children').read_text().split()==[child.name]
    assert all('T (stopped)' in (p/'status').read_text() for p in (child,launcher))
    for p in (child,launcher):
        for n in (p/'task'/p.name/'children').read_text().split():
            assert 'Z (zombie)' in Path('/proc',n,'status').read_text()
    assert read(s.JOBS/'gar185-five/retention118.json')['latest']==21000
    assert read(s.JOBS/'gar185-five/checkpoints/global_step_21000/size_complete.json')['step']==21000
    assert not (s.JOBS/'gar187-five').exists()
    return [boss,launcher,child]
def neworder():
    a=read(A/'priority.json')['schedule']
    assert read(s.Q)['order']==a and read(s.Q)['cards']==[5,6]
    i=a.index(prev.queue[-1])+1
    assert a[i:i+2] in (oldnames,targets)
    return a[:i]+targets+a[i+2:]
def publish():
    order=neworder()
    for p,key in [(A/'priority.json','schedule'),(s.Q,'order')]:
        state=read(p)
        state[key]=order
        save(p,state)
    assert neworder()==order
    save(T/'queued.json',dict(pid=os.getpid(),order=order,submitted=time.time(),state='after_x',start=0))
    print('PI187_QUEUED',os.getpid(),order,flush=True)
def switched():
    # Reuse the exact 50k+style+comparison path. Only replace the final resume signal.
    src=inspect.getsource(current.proceed)
    pivot="        os.kill(old.meta['pid'],signal.SIGCONT)"
    assert src.count(pivot)==1 and 'j.main()' in src
    src=src[:src.index(pivot)]+"        old.progress('completed-50k-before-pi187',rollouts=1200,groups=778)\n"
    ns=dict(vars(current))
    exec(compile(src,'switch50_to_pi187','exec'),ns)
    return ns['proceed']
def cpu():
    subprocess.run([sys.executable,'-Bu',R/'runner187.py','check'],cwd=R,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
def retire():
    # No GPU worker here. These three legacy lease holders cannot be reused with
    # the new draw table, model initialization or job name.
    assert all(read(current.out/'eval'/f'step-{step:06}'/'paired187.json')['n']==240 for step in prev.steps)
    assert read(current.out/'eval/done186.json')['rollouts']==1200
    current.old.idle()
    cpu()
    holders=frozen()
    ids=[(p,p.stat().st_ino) for p in holders]
    assert frozen()==holders
    for p,inode in ids:
        assert p.stat().st_uid==os.getuid() and p.stat().st_ino==inode
        os.kill(int(p.name),signal.SIGTERM if p==holders[0] else signal.SIGKILL)
    for _ in range(120):
        if not any(k.exists() for k in holders):break
        time.sleep(.25)
    assert not any(k.exists() for k in holders)
    save(T/'handoff.json',dict(pid=os.getpid(),time=time.time(),x_completed=True,protected_at=21000))
    os.execve(sys.executable,[sys.executable,'-Bu',str(R/'runner187.py'),'take'],dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=''))
def run():

    assert hashlib.sha256((B/'schedule187.py').read_bytes()).hexdigest()=='e7e0434b171e736fbdb87d09b118554e90870af58970e14c8bdb92cea1e1d7ec'
    frozen();print('proposed',neworder(),flush=True)
    cpu()
    prev.main(False)
    current.proceed=switched()
    prev.schedule=publish
    if sys.argv[1:]==['check']:return
    assert sys.argv[1:]==['replace']
    with (R/'waiting187.lock').open('a+') as once:
        fcntl.flock(once,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (L/'extend.lock').open('a+') as ticket:
            try:fcntl.flock(ticket,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:raise RuntimeError('The prior scheduler is no longer waiting')
        old=alive(3417678,B/'schedule187.py',1,2043392791)
        assert (old/'wchan').read_text().strip()=='locks_lock_inode_wait'
        assert (old/'task'/old.name/'children').read_text().strip()==''
        assert any((B/'schedule.lock').samefile(f) for f in (old/'fd').iterdir())
        assert read(H/'astra187/v2/progress.json')['services']
        with (B/'schedule.lock').open('a+') as lock:
            assert old.stat().st_ino==2043392791
            os.kill(int(old.name),signal.SIGTERM)
            fcntl.flock(lock,fcntl.LOCK_EX)
            (H/'pi185/cancel-panel').touch(exist_ok=True)
            prev.main(True)
            retire()
if __name__=='__main__':run()
