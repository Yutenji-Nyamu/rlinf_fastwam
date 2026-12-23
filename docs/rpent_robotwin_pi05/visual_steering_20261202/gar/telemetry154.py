"""Low-frequency resource sampling while the two formal four-setting evaluations run."""
from pathlib import Path
import json,time,subprocess,os
M=Path(__file__).resolve().parent
S=M.parent/'style-selection152'
def sample():
    x=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],timeout=6,text=True)
    gpu=[tuple(map(int,line.split(',')))for line in x.strip().splitlines()]
    av=int([v for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable')][0].split()[1])//1024
    return [round(time.time(),2),av,*gpu]
with (M/'formal-resource154.jsonl').open('a') as out:
    for step in [50000,45000]:
        rt=S/f'runtime-global_step_{step}'
        lim=time.time()+3600*9
        while time.time()<lim and not (rt/'verified.json').exists():
            if (rt/'styles.json').is_file():
                try:
                    out.write(json.dumps([step,*sample()])+'\n');out.flush()
                except (ValueError,OSError,subprocess.SubprocessError):pass
            time.sleep(8)
        if time.time()>=lim:break
