"""Hand off one small recovery capture at a saved step. Keep the 187 pool unchanged."""
import os,sys,subprocess,fcntl
import priority191 as pr
from early189 import h,idle
w=pr.old.W
D=h.T.parent/'recover192'
cam=w.parent/'cam192'
def prepared():
    src=h.read(D/'frozen.json')
    done=h.read(D/'verified-dry.json')
    assert done==h.read(D/'generation.json') and done['pool']=='pool188plus'
    assert 0<done['episodes']==src['episodes']==len(src['items']) and done['starts']==src['starts']
    assert not src['missing'] and not (D/'gpu.done').exists()
    assert (cam/'gpu187.py').is_file() and not (cam/'enable-contacts').exists()
    assert h.read(h.T/'continuation200/dispatch.json')['state']=='armed'
    return True
def photos(fg):
    idle()
    assert prepared() and h.owner()
    pr.old.go(fg,'recovery192')
    pr.old.event('capture',episodes=h.read(D/'frozen.json')['episodes'],resume=pr.old.step)
    with (D/'capture.log').open('ab')as log:
        code=subprocess.run([sys.executable,'-Bu',cam/'gpu187.py','capture_and_encode'],
            cwd=cam,stdin=subprocess.DEVNULL,stdout=log,stderr=log).returncode
    idle()
    assert code==0 and h.read(D/'gpu.done')['episodes']==h.read(D/'frozen.json')['episodes']
    with (D/'compact.log').open('ab')as log:
        perf=subprocess.run([sys.executable,'-Bu',w/'rendercheck192.py','test'],cwd=w,
                            stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        pr.old.event('native_boundary',code=perf.returncode)
    idle()
    with (D/'pack.log').open('ab')as log:
        p=subprocess.Popen([sys.executable,'-Bu',w/'pool192.py','pack'],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
            cwd=w,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    pr.old.event('reader_and_resume',reader=p.pid,step=pr.old.step)
if __name__=='__main__':
    pr.setup(int(sys.argv[2]))
    pr.old.trial=D
    pr.old.native.ready=prepared
    pr.old.batch=photos
    assert h.read(h.CK/'retention118.json')['latest']==pr.old.step-500
    with (w/'early/lock').open('a+')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='check':print(prepared(),pr.old.prepare()[0])
        elif sys.argv[1]=='arm':pr.old.take()
        else:raise ValueError
