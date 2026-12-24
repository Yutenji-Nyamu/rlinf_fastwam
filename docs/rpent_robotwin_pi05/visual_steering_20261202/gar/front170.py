"""Insert 170 immediately after an owned two-rank checkpoint within the current serialized queue."""
import os,sys,signal,time,subprocess,re
from pathlib import Path
from switch155 import G,M,B,OPS,read,write
from run152 import PY,ENV
if __name__=='__main__' and not os.path.samefile(PY,sys.executable):
    os.execve(PY,[str(PY),'-Bu',__file__,sys.argv[1]],dict(ENV,PYTHONPATH=str(OPS),CUDA_VISIBLE_DEVICES=''))
from run170 import H,J,Z,svc,confirm,digest,verified,Q,owner
from handoff158 import chain
R=G/'handoff166'
TARGET=M/'reB163.py'
INSERT="""
if sys.argv[1]=='run' and (M.parent/'handoff170/saved.json').is_file() and not (M.parent/'handoff170/claimed').exists():
    import os,subprocess
    base=M.parent.parents[2]
    entry=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(base/'ops'))
    with (M.parent/'handoff170/queue.log').open('ab')as log:
        ret=subprocess.run([sys.executable,'-Bu',M/'run170.py','run'],cwd=base,env=entry,stdout=log,stderr=log)
    if ret.returncode:raise RuntimeError('GAR170 handoff needs recovery, see queue.log')
"""
def identify():
    q=read(Q)
    assert q['stage']=='gar159_train' and q['cards']==[5,6] and q['part']==1 and Path(q['directory'])==svc.J
    assert owner(q['pid'])and read(Z/'saved.json')['controller']==q['pid']
    d=max(svc.J.glob('launches/*'))
    x=read(d/'driver-identity.json')
    assert x['uid']==os.getuid()and x['physical_gpus']==[5,6]and x['steps']==66500
    seq=chain(x['pid'],[d/'acceptance_driver.py',G/'train159-32-12/train142.py',M/'front163.py'])
    assert seq[0][1]==x['start'] and seq[-1][0]==q['pid']
    return d,seq
def main():
    assert __debug__ and not J.exists() and not (H/'saved.json').exists()
    confirm()
    d,seq=identify()
    assert not (Z/'159-error.json').exists() and not (Z/'return.json').exists()
    assert TARGET.resolve()==TARGET and digest(TARGET)==read(R/'armed.json')['new']
    original=TARGET.read_text()
    key='M=Path(__file__).resolve().parent\n'
    assert original.count(key)==1
    text=original.replace(key,key+INSERT)
    compile(text,'new-handoff','exec')
    k=verified(svc.J)+500
    assert k<66500 and k%500==0
    print('next',k,'controller',seq[-1][0],flush=True)
    if sys.argv[1]!='start':return
    fd=os.pidfd_open(seq[0][0]) if hasattr(os,'pidfd_open') and hasattr(signal,'pidfd_send_signal') else None
    plan=dict(time=time.time(),step=k,cards=[5,6],path=str(d),driver=seq[0][0],controller=seq[-1][0],
        batch=32,lr_steps=100000,follow=6503,order=['save159','probe170x12','precache170','train170_100000','170_eval19_follow93x3','resume159','159_eval19_follow93x3','B_6000_to_50000','B_eval19','supplement_4_3'])
    write(H/'armed.json',plan)
    write(H/'reB163.before',original)
    while read(svc.J/'retention118.json')['latest']<k:
        assert owner(seq[-1][0]) and time.time()-plan['time']<1250
        time.sleep(.22)
    assert verified(svc.J)==k and (d,seq)==identify()
    with (d/'driver.log').open('rb')as f:
        f.seek(max(0,d.joinpath('driver.log').stat().st_size-168000))
        s=int(re.findall(rb'([0-9]+)/66500 [^\r\n]*?train/loss=',f.read())[-1])
    assert k-1<=s<=k+6 and TARGET.read_text()==original
    assert read(svc.J/'checkpoints'/f'global_step_{k}'/'size_complete.json')['step']==k
    write(TARGET,text)
    try:
        assert TARGET.read_text()==text and (d,seq)==identify()and verified(svc.J)==k
        write(H/'saved.json',dict(plan,saved=time.time()))
        if fd is not None:signal.pidfd_send_signal(fd,signal.SIGTERM)
        else:
            assert (d,seq)==identify()
            os.kill(seq[0][0],signal.SIGTERM)
    except BaseException:
        write(TARGET,original)
        raise
    finally:
        if fd is not None:os.close(fd)
    for _ in range(320):
        if (H/'claimed').exists():
            assert read(d/'outcome.json')['cleanup_completed'] and verified(svc.J)==k
            if TARGET.read_text()==text:write(TARGET,original)
            write(H/'handoff.json',dict(time=time.time(),from_step=k,baseline_retained=True,entry_restored=TARGET.read_text()==original))
            print('passed',k,flush=True)
            return
        time.sleep(1)
    raise RuntimeError('handoff log requires review')
if __name__=='__main__':main()
