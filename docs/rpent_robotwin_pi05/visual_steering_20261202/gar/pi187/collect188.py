"""One-shot CPU receipts once the 32 physical scenes and independent recovery labels are ready."""
import sys,os,fcntl,time,subprocess,traceback
from pathlib import Path
W=Path(__file__).resolve().parent
H=W.parents[1]/'handoff182'
panel=H/'astra187/v2/serial187/contact188-6-18'
pool=H/'pool188/full'
def wait(file,seconds):
    until=time.time()+seconds
    while not file.exists():
        if time.time()>until:raise TimeoutError(file)
        time.sleep(5)
def run(script,*params):
    print(time.strftime('%H:%M:%S'),script,*params,flush=True)
    return subprocess.run([sys.executable,'-Bu',str(W/script),*params],cwd=W).returncode
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    with (W/'post.lock').open('a+')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        wait(panel/'done.json',3600)
        codes=[]
        for args in [('contactaudit188.py',),('alarms188.py','new'),('trackdraft188.py','new'),('receipt188.py',)]:
            codes.append(run(*args))
        if not (W/'slices188.json').exists():codes.append(run('budgetslice188.py','replay'))
        print('review status',codes,flush=True)
        wait(pool/'check188.json',1200)
        codes.append(run('readpi188.py'))
        print('all status',codes,flush=True)
        assert not any(codes)
