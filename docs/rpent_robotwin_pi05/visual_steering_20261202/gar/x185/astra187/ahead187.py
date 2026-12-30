"""Backfill the same bank from the tail. Share original policy and PC services. No extra seeds."""
from matched187 import *
from pathlib import Path
root=here/'v2';extra=root/'ahead187';original=w.read(root/'progress.json')['services']
def start_early(key,card):
    cfg=w.environment(card)
    cfg.update(SIM_TWIN_TASK=w.TASKS[int(key[0])],X185_SOCKET=os.environ['X185_SOCKET'],
       SOLVER_CACHE_VERIFIED=str(ev.M.parents[2]/'solver-cache-verified.json'),ASTRA187_LEDGER='ahead187')
    cfg['PYTHONPATH']+=os.pathsep+str(ev.M/'multi181')
    return w.launch(True,[w.AP,'-Bu',here/'live187.py',key,root/'spool'],cfg,extra/(key+'.log'))
def ahead():
    items=w.read(here/'bank.json')
    keys=[f"{z['t']}-{z['seed']}-{z['policy']}" for z in reversed(items)]
    assert len(set(keys))==480
    extra.mkdir(exist_ok=True)
    jobs={};tried=set();began=time.time();next_launch={5:0,6:0};peaks={5:0,6:0}
    with (extra/'stats.jsonl').open('a',buffering=1)as log:
        while not (root/'spool/done').exists():
            for k,p in list(jobs.items()):
                if p.poll()is not None:
                    print(time.ctime(),k,p.returncode,flush=True)
                    del jobs[k]
            stage=w.read(root/'progress.json')
            if not stage['services']:break
            peers=w.read(root/'matched187/progress.json')
            load={}
            pressure=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
            for line in pressure.splitlines():
                i,mem,busy=map(int,line.split(','))
                peaks[i]=max(peaks[i],mem);load[i]=[mem,busy]
            want=False
            for side,card,cap in [('pi',5,6),('x',6,9)]:
                if not original.get(side) or stage['services'].get(side)!=original[side]:continue
                candidates=[k for k in keys if k.endswith('-'+side) and k not in tried and k not in stage['active']
                      and not any((root/n/k).exists()for n in ['live','ahead187','matched187'])]
                if len(candidates)<25:continue
                want=True
                if (root/'ahead.stop').is_file():continue
                if not online(root/'spool',[side]) or time.time()-stage['time']>25:continue
                other=sum(k.endswith('-'+side) for k in peers['active'])
                own=sum(k.endswith('-'+side) for k in jobs)
                if own+other+{'pi':2,'x':6}[side]>=cap:continue
                if load[card][0]>63900 or time.time()<next_launch[card]:continue
                k=candidates[0];tried.add(k)
                jobs[k]=start_early(k,card)
                next_launch[card]=time.time()+24
                print(time.ctime(),'begin',k,flush=True)
            w.save(extra/'state.json',dict(at=time.time(),start=began,active={k:v.pid for k,v in jobs.items()},peaks=peaks))
            print(json.dumps(dict(at=time.time(),gpu=load,active=list(jobs),base=list(stage['active']),redo=list(peers['active']))),file=log)
            if not jobs and (not want or (root/'ahead.stop').is_file()):break
            time.sleep(5)
if __name__=='__main__':
    with (root/'ahead.lock').open('a+')as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ahead()
