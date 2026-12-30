"""One exclusive pass only. After a coordinated 5/6 handoff use the captured ledger to resume."""
from cohort187 import *
from pathlib import Path
import subprocess,fcntl,time
def worker(args,gpu=''):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    env.pop('VK_DRIVER_FILES',None);env.pop('VK_ICD_FILENAMES',None)
    cmd=[sys.executable,'-Bu',str(R/args[0]),*args[1:]]
    with (D/(args[0]+gpu+'.log')).open('ab')as out:
        p=subprocess.Popen(cmd,cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=out)
        print(*args,'gpu',gpu,p.pid,flush=True);return p

def run():
    assert sys.argv[1]=='capture_and_encode'
    assert not (D/'gpu.done').exists() and (D/'frozen.json').exists()
    start=time.time()
    with (D/'hardware.lock').open('a+')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (D/'pool.json').exists():
            prior=read(D/'wave.json')['wave'] if (D/'wave.json').exists() else None
            cap=worker(['capture187.py','record','24'])
            while cap.poll()is None and (not (D/'wave.json').exists() or read(D/'wave.json')['wave']==prior):time.sleep(1.)
            if cap.poll() is not None:assert cap.returncode==0 and (D/'pool.json').exists()
        else:cap=None
        ps=[worker(['teacher187.py','worker'],gpu)for gpu in ['5','6']]
        if cap is not None:
            code=cap.wait()
            if code!=0 or not (D/'pool.json').exists():
                for p in ps:
                    if p.poll()is None:p.terminate()
                print('capture incomplete',code,[p.wait()for p in ps],flush=True)
                return 1
        codes=[p.wait()for p in ps]
        keys=[r['key']for r in read(D/'pool.json')['items']]
        assert len(keys)==58 and all((Path.home()/'gar183/pool187/by_key'/(k+'.safetensors')).is_file()for k in keys),codes
        end=time.time()
        save(D/'gpu.done',dict(ended=end,seconds=end-start,local=time.strftime('%Y-%m-%d %H:%M:%S %z'),episodes=len(keys),codes=codes))
        print('released',end,end-start,flush=True)
        return 0
if __name__=='__main__':sys.exit(run())
