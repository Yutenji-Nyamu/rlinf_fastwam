"""Run an actual subset of the native baseline and then the paired challenge, one workload at a time."""
from pathlib import Path
import os,sys,time,signal,json,fcntl,subprocess,traceback
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'work187'))
import midwatch187 as h
from idle188 import idle
import pure188 as native
trial=W/'early'
trial.mkdir(exist_ok=True)
def event(label,**data):
    x=dict(at=time.time(),label=label,**data)
    h.save(trial/'status.json',x)
    print(time.strftime('%F %T'),x,flush=True)
def pilots(jobs):
    from concurrent.futures import ThreadPoolExecutor
    def worker(item):
        slot,j=item
        g=5+slot%2
        d=native.D/f"{j['t']}-{j['s']}"
        d.mkdir(exist_ok=True)
        score=d/'result.json'
        if score.exists():return 'done'
        with (d/'events.log').open('ab')as log:
            code=subprocess.run(native.make(j,g,True),cwd=native.B/'rpent',stdin=subprocess.DEVNULL,
                stdout=log,stderr=log).returncode
        print(d.name,code,score.exists(),flush=True)
        return score.exists()
    assert native.ready()
    (native.S/'ready').touch()
    with (native.D/'gate.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(8)as pool:
            return list(pool.map(worker,enumerate(jobs)))
def selected():
    ids=[(0,53),(1,74),(2,52),(3,22),(4,490),(4,138),(1,70),(2,41)]
    bank=native.read(native.D/'panel.json')
    assert bank==list(native.panel())
    panel={(row['t'],row['s']):row for row in bank}
    return [panel[k]for k in ids]
def go(fg,stage):
    save=h.save
    tag=dict(fg,name='pi187_'+stage,phase='eval',at=step,time=time.time())
    save(h.F/'foreground.json',tag)
    save(h.Q,dict(h.read(h.Q),**tag,stage='gar187_'+stage))
def batch(fg):
    idle()
    go(fg,'astra_native8')
    event('native',at_step=step)
    res=pilots(selected())
    event('native_finished',completed=res)
    # Accept the next tested panel only if both the PC and server are ready.
    for tag in ['matrix','adjust']:
        if not (trial/(tag+'.ready')).exists():break
        idle()
        go(fg,'astra_'+tag)
        event(tag)
        code=subprocess.run([sys.executable,'-Bu',W/'trial189.py',tag],cwd=W).returncode
        event(tag+'_return',code=code)
        if code:break
    idle()
def ident(p):
    return (p.stat().st_uid,p.stat().st_ino,(p/'stat').read_text().split()[3],(p/'cmdline').read_bytes())
def prepare():
    assert __debug__ and not os.environ.get('CUDA_VISIBLE_DEVICES')
    fg=h.curr()
    assert fg['name']=='pi187_train' and fg['phase']=='run' and fg['part']<23 and fg['at']<step<fg['to']
    z=h.waiting()
    launch=max((h.CK/'launches').glob('*/driver-identity.json'),key=lambda k:k.stat().st_mtime).parent
    idn=h.read(launch/'driver-identity.json')
    d=Path('/proc',str(idn['pid']))
    assert idn['physical_gpus']==[5,6] and idn['steps']==fg['to']
    assert idn['namespace']=='VisualSteeringSft187_joint_64_12'
    assert ident(d)[0]==ident(z)[0]==os.getuid() and ident(d)[2]==z.name
    assert int((d/'stat').read_text().split()[21])==idn['start'] and os.fsencode(launch/'acceptance_driver.py')in ident(d)[3].split(b'\0')
    assert (z/'wchan').read_text()=='do_wait'
    assert 'if code in (-9,137):return True' in (h.F/'guard182.py').read_text()
    assert 'ops.cleanup_namespace(namespace' in (launch/'acceptance_driver.py').read_text()
    assert not any(h.F.glob('hold.*')) and not (h.F/'pause').exists()
    assert native.ready() and len(selected())==8
    for i,c in enumerate(selected()):native.make(c,5+i%2,True)
    return fg,z,d,launch
def take():
    fg,z,d,launch=prepare()
    orig=ident(z),ident(d)
    assert h.read(h.CK/'retention118.json')['latest']==step-500
    event('armed',step=step)
    while True:
        n=h.read(h.CK/'retention118.json')['latest']
        if n>=step:break
        assert h.curr()==fg
        time.sleep(1)
    assert n==step and h.read(h.CK/f'checkpoints/global_step_{step}/size_complete.json')['step']==step
    assert native.ready() and h.curr()==fg and h.waiting()==z and orig==(ident(z),ident(d))
    assert (z/'wchan').read_text()=='do_wait'
    # Preserve the owner, its lock and the populated cache. Graceful termination
    # goes only to this job's saved driver; its own finally cleans its namespace.
    rd,wr=os.pipe()
    watcher=os.fork()
    if not watcher:
        os.close(wr)
        try:os.read(rd,1)
        finally:
            if z.exists() and ident(z)==orig[0] and (z/'stat').read_text().split()[2]=='T':os.kill(int(z.name),signal.SIGCONT)
            h.release();os._exit(0)
    os.close(rd)
    try:
        os.kill(h.PID,signal.SIGSTOP)
        os.kill(int(z.name),signal.SIGSTOP)
        time.sleep(.3)
        assert h.owner() and all((p/'stat').read_text().split()[2]=='T'for p in [h.P,z])
        assert orig==(ident(z),ident(d))
        event('handoff',saved=step)
        os.kill(int(d.name),signal.SIGTERM)
        end=time.time()+180
        while d.exists() and (d/'stat').read_text().split()[2]!='Z':
            if time.time()>end:raise TimeoutError('drain')
            time.sleep(1)
        assert h.read(launch/'outcome.json')['cleanup_completed'] and h.owner()
        assert ident(z)==orig[0] and (z/'stat').read_text().split()[2]=='T'
        assert d.exists() and (d/'stat').read_text().split()[2]=='Z'
        # The stopped submitter only waits on the now finished child. The owner
        # handles interrupted submissions via its existing retry-from-save path.
        os.kill(int(z.name),signal.SIGKILL)
        assert h.read(h.CK/'retention118.json')['latest']==step
        batch(fg)
    finally:
        try:
            h.save(h.F/'foreground.json',fg)
            h.save(h.Q,dict(h.read(h.Q),**fg,stage='gar182_pi187_train'))
        finally:
            os.close(wr);os.waitpid(watcher,0)
        event('resume',step=step)
if __name__=='__main__':
    step=int(sys.argv[2])
    with (trial/'lock').open('a+')as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='check':
            print('ready',prepare()[0],native.ready())
        elif sys.argv[1]=='arm':
            try:take()
            except BaseException:
                event('check',error=traceback.format_exc()[-580:]);raise
