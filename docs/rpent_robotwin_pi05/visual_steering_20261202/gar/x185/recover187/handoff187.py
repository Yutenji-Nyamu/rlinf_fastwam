from cohort187 import M,R,D
import subprocess,time,os,sys
assert (R/'gpu187.py').exists() and not (D/'gpu.done').exists()
for _ in range(600):
    if (M/'xlong186/checks187/bench.done').is_file():
        gpu=subprocess.check_output(['nvidia-smi','--id=5,6','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        used=list(map(int,gpu.split()))
        if len(used)==2 and max(used)<512:
            os.execv(sys.executable,[sys.executable,'-Bu',str(R/'gpu187.py'),'capture_and_encode'])
    time.sleep(1)
raise RuntimeError('check parent handoff')
