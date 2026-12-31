"""Only hand off after all compute and graphics clients on both assigned GPUs have left."""
import subprocess,time,re
def vacant():
    lines=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
    mem=dict(tuple(map(int,l.split(','))) for l in lines.splitlines())
    if set(mem)!={5,6} or max(mem.values())>=1024:return False
    info=subprocess.check_output(['nvidia-smi','-i','5,6'],text=True)
    if 'Processes:' not in info:return False
    return not re.search(r'^\|\s*\d+\s+\S+\s+\S+\s+\d+\s+',info.split('Processes:')[-1],re.M)
def idle():
    end=time.monotonic()+150
    while time.monotonic()<end:
        if vacant():return
        time.sleep(2)
    raise RuntimeError('GPU 5/6 still in use')
