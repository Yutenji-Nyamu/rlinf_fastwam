"""Top up exactly the old-policy scenes, using live RPCs while the main evaluator continues."""
from launch187 import *
import subprocess
root=here/'v2'
dest=root/'matched187'
def gpu(i):
    return int(subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=memory.used','--format=csv,noheader,nounits']))
def start(side,key):
    card={'x':6,'pi':5}[side]
    cfg=w.environment(card)
    cfg.update(SIM_TWIN_TASK=w.TASKS[int(key[0])],X185_SOCKET=os.environ['X185_SOCKET'],
        ASTRA187_LEDGER='matched187',SOLVER_CACHE_VERIFIED=str(ev.M.parents[2]/'solver-cache-verified.json'))
    cfg['PYTHONPATH']+=os.pathsep+str(ev.M/'multi181')
    return w.launch(True,[w.AP,'-Bu',here/'onepass187.py',key,root/'spool'],cfg,dest/(key+'.log'))
def redo():
    dest.mkdir(exist_ok=True)
    pending={}; active={}; attempts=collections.Counter()
    onstart=w.read(root/'progress.json')
    # Scope is only old-protocol episodes. Never re-run a one-pass episode.
    while True:
        pg=w.read(root/'progress.json')
        previous=[d.parent.name for d in sorted((root/'live').glob('*/result.json')) if w.read(d).get('protocol')!='onepass187']
        for s,p in list(active.items()):
            if p.poll() is not None:
                print(time.ctime(),s,p.returncode,flush=True)
                del active[s]
        remaining=[key for key in previous if not (dest/key/'result.json').is_file()]
        legacy=[k for k in pg['active'] if not(root/'live'/k/'protocol187.json').exists()]
        w.save(dest/'progress.json',dict(required=previous,missing=remaining,live_old=legacy,active={k:p.pid for k,p in active.items()},time=time.time()))
        if not remaining and not legacy and not active:
            time.sleep(5)
            if w.read(root/'progress.json')['time']>pg['time']:
                if len(previous)==len([d for d in (root/'live').glob('*/result.json') if w.read(d).get('protocol')!='onepass187']):break
        for side,card,limit in [('pi',5,2),('x',6,2)]:
            if pg['services'].get(side)!=onstart['services'].get(side)or side not in pg['services']:continue
            if sum(z.endswith('-'+side)for z in active)>=limit:continue
            candidates=[k for k in remaining if k not in active and k not in pg['active'] and k.endswith('-'+side) and attempts[k]<2]
            if not candidates or not online(root/'spool',[side]) or gpu(card)>64000:continue
            k=candidates[0];attempts[k]+=1
            print(time.ctime(),'onepass',k,'card',card,flush=True)
            active[k]=start(side,k)
        if not active and not legacy and not any(attempts[k]<2 for k in remaining):break
        if not pg['services'] and not active:break
        time.sleep(2)
    print('end',len(previous),len(remaining),flush=True)
if __name__=='__main__':
    with (root/'matched187.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        redo()
