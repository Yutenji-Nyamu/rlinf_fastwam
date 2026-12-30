"""Run two exclusive, same-scene physics tests after the stopped wave has released the GPUs."""
import os,sys,subprocess,time,fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from trial187 import run
D=Path(__file__).resolve().parent
L=D.parent
M=L.parent
flag=M/'five182/hold.eval'
with (D/'exclusive.lock').open('w') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (L/'extend.lock').open('a')as other:
        fcntl.flock(other,fcntl.LOCK_EX)
        assert not Path('/proc/142718').exists() or 'Z (zombie)' in Path('/proc/142718/status').read_text()
        for _ in range(90):
            ram=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=memory.used','--format=csv,noheader,nounits']).split()
            if len(ram)==2 and max(map(int,ram))<512:break
            time.sleep(2)
        else:raise RuntimeError('cards in use')
        assert flag.read_text()=='X186-187-resize-after-double-oom-142718'
        with ThreadPoolExecutor(2)as exe:
            for duo,n in [(['cold0','defer0'],28),(['cold1','fast1'],235)]:
                calls=[exe.submit(run,j,label,n) for j,label in enumerate(duo,5)]
                for x in calls:x.result()
        (D/'bench.done').write_text(str(time.time()))
