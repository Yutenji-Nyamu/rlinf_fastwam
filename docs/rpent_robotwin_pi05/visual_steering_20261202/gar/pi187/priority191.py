"""One 187 interlude. Keep both GPUs on one workload. Reuse the verified 81k handover."""
import os,sys,inspect,time,fcntl,traceback,subprocess
from pathlib import Path
import early189 as old
from early189 import h,idle,native
root=old.W/'priority191'
root.mkdir(exist_ok=True)
old.trial=root
mid=h.T/'mid100'
def phase(fg,name,order):
    old.go(fg,name)
    assert h.owner()
    for f,k in ((h.T/'queued.json','order'),(h.F/'priority.json','schedule'),(h.Q,'order')):
        z=h.read(f);z[k]=order
        if f.name=='queued.json':z['state']=order[0]
        h.save(f,z)
def batch(fg):
    idle()
    before=h.read(h.T/'queued.json')['order']
    assert h.read(h.Q)['order']==h.read(h.F/'priority.json')['schedule']==before
    rest=[r for r in before if not r.startswith('pure Astra ')]
    label='pure Astra RPent 5 x 48, complete missing only'
    try:
        if not (mid/'done.json').is_file():
            phase(fg,'mid100',['pi187 100k finish pending reviews',label]+rest)
            old.event('resume_100k')
            with (mid/'evaluation.log').open('ab') as log:
                code=subprocess.run([sys.executable,'-Bu',h.R/'mid100.py','run'],cwd=h.R,stdout=log,stderr=log).returncode
            old.event('panel_returned',code=code,verified=(mid/'done.json').is_file())
            if (mid/'done.json').is_file():
                assert h.read(mid/'done.json')['physics']==864
                h.save(mid/'dispatch.json',dict(at=time.time(),state='panel_returned',owner=h.PID,pid=os.getpid(),part=fg['part']))
            idle()
        if not native.ready():return
        phase(fg,'astra_native240',[label]+rest)
        old.event('native',step=old.step)
        code=subprocess.run([sys.executable,'-Bu',old.W/'native191.py','run'],cwd=old.W,stdin=subprocess.DEVNULL).returncode
        old.event('native_returned',code=code,complete=(native.D/'done.json').exists())
        idle()
    finally:
        phase(fg,'resume',rest if (native.D/'done.json').exists() else before)
def setup(step):
    txt=inspect.getsource(old.prepare)
    assert txt.count("fg['part']<23")==1
    exec(compile(txt.replace("fg['part']<23","23<fg['part']<29"),'handover191','exec'),vars(old))
    old.batch=batch;old.step=step
if __name__=='__main__':
    setup(int(sys.argv[2]))
    with (old.W/'early/lock').open('a+') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert h.read(mid/'local-ready.json')['physics']==624
        assert (old.W/'native191.py').is_file()
        assert h.read(h.T/'continuation200/dispatch.json')['state']=='armed'
        assert h.read(h.CK/'retention118.json')['latest']==old.step-500
        assert (old.W/'early/status.json').exists()
        if sys.argv[1]=='check':print('ok',old.prepare()[0])
        elif sys.argv[1]=='arm':
            try:old.take()
            except BaseException:
                old.event('inspect',error=traceback.format_exc()[-700:]);raise
        else:raise ValueError
