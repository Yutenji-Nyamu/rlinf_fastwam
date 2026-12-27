"""Install one synchronous handoff at the start of joint prefill 16 only."""
from pathlib import Path
import fcntl, hashlib, os, shutil, signal, subprocess, sys, time, traceback

A=Path(__file__).resolve().parent
G=A.parent.parent
DECK=G/'train182-joint-32-12'
H=G/'handoff182/mid182'
ORIGINAL='684671901aa4b6e157873cd3cf803a6cd7ec13ac3dbbadc8cf2233481a3f7791'
ROLLOUT='aa6bb0e6fbfc725c9ced276bfe38262bddfb5eb7bdfb60097b9f9af545919fb6'
HOOK="""    if sys.argv[1]=='fill' and READ(HERE/'active159.json')['part']==15:
        gate=HERE.parent/'review146/five182/armhalf182.py'
        subprocess.run([sys.executable,'-Bu',gate,'gate'],cwd=gate.parent,env=dict(os.environ,PYTHONPATH=''))
"""
def sha(raw):return hashlib.sha256(raw).hexdigest()
def once(text,old,new):
    assert text.count(old)==1
    return text.replace(old,new)
def generate(raw):
    assert sha(raw)==ROLLOUT
    # Keep the exact formal behavior for 'scores'. Never connect a previewer for autonomous.
    x=once(raw.decode(),'if not ep.t:ctrl=',"if not ep.t and 'autonomous' not in path.parts:ctrl=")
    x=once(x,'            else:choose_req,r,act,accept=choose(',
           "            elif 'autonomous' in path.parts:choose_req=req\n            else:choose_req,r,act,accept=choose(")
    x=once(x,'    keep=link is True',"    keep=link is True and 'autonomous' not in path.parts")
    x=once(x,'link=True if use else Link(t) if t else None',
           "link=None if 'autonomous' in queue.parts else True if use else Link(t) if t else None")
    return x.encode()
def ensure(file,data):
    if file.suffix=='.py':compile(data,str(file),'exec')
    if not file.exists():
        with file.open('xb')as f:f.write(data)
    assert file.is_file() and not file.is_symlink() and file.read_bytes()==data
def prepare():
    H.mkdir(exist_ok=True)
    native=A.parent/'native-mid182'
    native.mkdir(exist_ok=True)
    assert native.resolve()==native and native.stat().st_uid==os.getuid()
    for name in ('screen181.py','worker181.py'):
        ensure(native/name,(A.parent/'multi181'/name).read_bytes())
    ensure(A/'halfroll182.py',generate((A/'rollout182.py').read_bytes()))
    orig=(DECK/'train142.py').read_bytes()
    assert sha(orig)==ORIGINAL
    ensure(H/'launcher.before',orig)
    modified=once(orig.decode(),'    main(sys.argv[1])',HOOK+'    main(sys.argv[1])').encode()
    compile(modified,'train142.py','exec')
    return modified
def install():
    import half182 as m
    from eval182 import Q
    modified=prepare()
    assert m.precheck() and m.confirmed(m.JOB,'joint')<m.N
    q=m.read(Q)
    assert q['mode']=='joint' and q['part']<15 and q['cards']==[5,6]
    assert (A/'run182.pid').read_text().strip()==str(m.read(A/'foreground.json')['pid'])
    assert m.read(H/'checked.json')['ok']
    entry=DECK/'train142.py'
    assert entry.resolve()==entry and entry.stat().st_uid==os.getuid()
    tmp=DECK/'train142.midstage'
    ensure(tmp,modified)
    shutil.copymode(entry,tmp)
    assert sha(entry.read_bytes())==ORIGINAL
    os.replace(tmp,entry)
    assert entry.read_bytes()==modified
    m.write(H/'armed.json',dict(step=m.N,checkpoint_only=True,after_segment=15,before_segment=16,
             original=ORIGINAL,launcher=sha(modified),scenes=sha((A/'halfseeds182.json').read_bytes()),
             current_part=q['part'],at=time.time(),timeout_s=10800))
    print(m.read(H/'armed.json'))
def group_end(child):
    # All evaluation workers belong to a fresh session. The calling trainer is outside it.
    assert child.pid!=os.getpgrp()
    for sig in (signal.SIGTERM,signal.SIGKILL):
        try:os.killpg(child.pid,sig)
        except ProcessLookupError:break
        time.sleep(4)
    child.wait()
def gate():
    import half182 as m
    from maps174 import available
    from space182 import MIN_DATA
    with (H/'once.lock').open('a+')as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if (H/'started.json').is_file():return
        m.check_boundary()
        start=time.time()
        arm=m.read(H/'armed.json')
        assert sha((A/'halfseeds182.json').read_bytes())==arm['scenes']
        assert sha((DECK/'train142.py').read_bytes())==arm['launcher']
        m.write(H/'started.json',dict(time=start,step=m.N))
        rc=-1
        try:
            if shutil.disk_usage(H).free<MIN_DATA+(12<<30):raise RuntimeError('insufficient space for panel')
            with (H/'experiment.log').open('ab') as log:
                child=subprocess.Popen([sys.executable,'-Bu',A/'half182.py','run'],cwd=A,
                    start_new_session=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                m.write(H/'session.json',dict(pid=child.pid,step=m.N))
                try:rc=child.wait(timeout=arm['timeout_s'])
                finally:group_end(child)
        except Exception:
            traceback.print_exc()
        finally:
            m.write(H/'returned.json',dict(rc=rc,time=time.time(),elapsed=time.time()-start))
            print('GAR182 midpoint release',rc,flush=True)
            m.ev.idle()
            need=m.read(m.ev.Q)['host_gib']+96
            while available()<need or shutil.disk_usage(m.JOB).free<MIN_DATA:time.sleep(20)
if __name__=='__main__':
    if sys.argv[1]=='gate':gate()
    elif sys.argv[1]=='install':install()
    elif sys.argv[1]=='prepare':print(sha(prepare()))
    else:raise ValueError(sys.argv)
