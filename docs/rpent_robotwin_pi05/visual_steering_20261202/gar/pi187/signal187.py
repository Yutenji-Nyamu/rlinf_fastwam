"""Read published rank snapshots. No model hooks or extra device tensors."""
from midwatch187 import T,CK,F,read
import os,sys,json,subprocess,time,fcntl,statistics
def aux():
    ab=[read(CK/f'train143-{i}.json')['aux185']for i in range(2)]
    t=ab[0]['step']
    if t!=ab[1]['step'] or t<2000:return
    out={k:sum(q[k] for q in ab)/2 for k in ['action','absolute','relative','vision','weighted_aux']}
    w=[out['absolute']*.15,out['relative']*.015,out['vision']*.3]
    return dict(step=t,**out,weighted=w,residual=sum(w)-out['weighted_aux'])
def run():
    p=T/'signal187.jsonl'
    end=read(CK/'recipe.json')['steps']
    with p.open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f.seek(0)
        last=max([0]+[json.loads(line)['step']for line in f if line.endswith('\n')])
        while True:
            try:
                v=aux()
                if v and v['step']>last:
                    last=v['step'];print(json.dumps(v),file=f,flush=True)
                if last>=end or (T/'final/done48.json').exists():return
                state=read(T/'feed187/state.json')
                if state['state']=='running' or (last<=13500 and state['state'] in ['armed','returned','resumed_checkpoint'] and read(F/'foreground.json').get('phase')=='run'):
                    raw=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],timeout=8,text=True)
                    mem=int(next(line.split()[1]for line in open('/proc/meminfo') if line.startswith('MemAvailable:')))
                    cards=[[int(k)for k in line.split(',')]for line in raw.splitlines()]
                    print(json.dumps([time.time(),last,state.get('sample',state['state']),mem,cards]),flush=True)
            except (OSError,ValueError,KeyError,subprocess.SubprocessError) as e:
                print('no_sample',type(e).__name__,flush=True)
            time.sleep(5 if last<=13500 else 12)
if __name__=='__main__':run()
