"""Post-camera CPU packing and reader audit. Never schedules a training job."""
from cohort187 import *
import time,subprocess
def wait(path):
    while not path.exists():
        if (D/'hold').exists():raise SystemExit('hold')
        time.sleep(3)
def run(file,args=[]):
    subprocess.run([sys.executable,'-Bu',str(R/file),*args],check=True)
if __name__=='__main__':
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    wait(D/'verified_issued.json')
    run('merge187.py',['full'])
    wait(D/'gpu.done')
    run('pack187.py')
    print('merge done',time.time(),flush=True)
