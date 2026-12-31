"""Single exclusive camera and teacher pass at an existing complete pi187 save."""
from pathlib import Path
import subprocess,time,os,sys,fcntl
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'work187'))
import midwatch187 as guard
E=guard.T.parent/'recover188'
def notice(phase,**more):
    guard.save(E/'dispatch.json',dict(phase=phase,epoch=time.time(),owner=guard.PID,**more))
    print(phase,more,flush=True)
def take(fg):
    assert guard.read(E/'frozen.json')['episodes']==30
    from idle188 import idle
    idle()
    stage=dict(fg,name='pi188_records',phase='capture',at=step,time=time.time())
    guard.save(guard.F/'foreground.json',stage)
    guard.save(guard.Q,dict(guard.read(guard.Q),**stage,stage='gar188_records'))
    notice('photos_and_teacher',resume=step)
    subprocess.run([sys.executable,'-Bu',W/'gpu187.py','capture_and_encode'],cwd=W,check=True)
    assert guard.read(E/'gpu.done')['episodes']==30
    with (W/'pack.log').open('ab')as out:
        p=subprocess.Popen([sys.executable,'-Bu',W/'build188.py','pack'],cwd=W,stdout=out,stderr=out,start_new_session=True)
    notice('cpu_pack_and_resume',resume=step,packing=p.pid)
def filling():
    z=Path('/proc',(guard.T/'production-child.pid').read_text().strip())
    assert z.stat().st_uid==os.getuid() and int((z/'stat').read_text().split()[3])==guard.PID
    assert (z/'cmdline').read_bytes().split(b'\0')[-3:-1]==[os.fsencode(guard.D/'train142.py'),b'fill']
    assert (guard.P/'wchan').read_text().strip()=='do_wait' and (guard.P/'stat').read_text().split()[2]=='S'
    return z
def eligible(fg,n):
    if fill:return fg['name']=='pi187_train' and fg['phase']=='fill' and fg['at']==step and n==step
    return fg['name']=='pi187_train' and fg['phase']=='run' and fg['to']==step and n==step-500
if __name__=='__main__':
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and not(E/'gpu.done').exists()
    step=int(sys.argv[1])
    fill=sys.argv[2:]==['fill']
    if fill:guard.waiting=filling
    assert step<100000 and guard.owner()
    with (E/'photos.lock').open('a+')as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert guard.read(E/'frozen.json')['episodes']==30 and guard.read(E/'frozen.json')['missing']==[]
        assert guard.read(guard.T.parent/'pool188/test/x186/prepared.json')['episodes']==3011
        notice('armed',step=step)
        while True:
            current=guard.curr()
            latest=guard.read(guard.CK/'retention118.json')['latest']
            if eligible(current,latest):break
            assert latest<step
            time.sleep(4)
        guard.exclusive_step(step,eligible,take,notice,lambda:None)
        assert guard.owner()
        notice('released',step=step)
