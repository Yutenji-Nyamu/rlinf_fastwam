"""Single coordinated interruption, only between full RGB trajectories."""
from cohort187 import *
import fcntl,subprocess,time
def idle():
    gpu=subprocess.check_output(['nvidia-smi','--id=5,6','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
    used=list(map(int,gpu.split()))
    return len(used)==2 and max(used)<512
wave=D/read(D/'wave.json')['wave']
assert (wave/'stop').is_file() and not (D/'gpu.done').exists()
def run():
    with (D/'pilot.lock').open('a+')as plk:
        fcntl.flock(plk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (D/'hardware.lock').open('a+')as lk:
            fcntl.flock(lk,fcntl.LOCK_EX)
            completed=read(D/'partial.json')['items']
            mask={v['key']for v in completed}
            claims=set((wave/'claimed').read_text().splitlines())
            print('handoff',len(mask),len(claims),flush=True)
            while not idle():time.sleep(1)
            save(D/'pilot.ready',dict(time=time.time(),wave=wave.name,claims=len(claims),complete=len(mask),pending=sorted(claims-mask)))
            print('released',time.time(),flush=True)
            while not (D/'pilot.done').is_file() or not idle():time.sleep(1)
            assert not (D/'gpu.done').exists()
            save(D/'pilot.returned',dict(time=time.time(),remaining=58-len(mask)))
            print('resume',time.time(),flush=True)
        os.execv(sys.executable,[sys.executable,'-Bu',str(R/'gpu187.py'),'capture_and_encode'])
if __name__=='__main__':run()
