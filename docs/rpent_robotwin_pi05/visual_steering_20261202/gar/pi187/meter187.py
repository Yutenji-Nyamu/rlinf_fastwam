"""Record CPU, VRAM and step counters for the two assigned devices. Stops at the first persistent checkpoint."""
from volumes187 import *
import subprocess
def samples():
    stop=time.time()+4400
    with (R/'watch187.jsonl').open('a') as out:
        while time.time()<stop:
            try:
                ob=sample()
                if ob['owner']!=read(T/'entered.json')['pid']:break
                ob['device']=[list(map(int,r.split(',')))for r in subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=12).splitlines()]
                ob['step']=[read(f)['step'] for f in sorted(job.glob('train143-?.json'))]
                if (job/'retention118.json').is_file():ob['save']=read(job/'retention118.json')['latest']
                print(json.dumps(ob),file=out,flush=True)
                if ob.get('save',0)>=500 and (job/'checkpoints/global_step_500/size_complete.json').is_file():break
                time.sleep(8 if ob['phase']=='fill'else 4)
            except Exception as e:print(str(e)[:75],flush=True);time.sleep(7)
if __name__=='__main__':samples()
