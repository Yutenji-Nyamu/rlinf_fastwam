"""One memory-failure retry at the existing GAR159 -> B handoff. Same cards and optimizer."""
import contextlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
from unittest.mock import patch
from hold166 import R,W,Z,borrow,memory,owner
from switch155 import read,write,G,B,M
import serve159 as job
from handoff158 import Q,idle
from run152 import ENV,PY

def memory_error(text):
    return bool(re.search(r'out\s*of\s*memory|outofmemoryerror|memoryerror|oom[-_ ]?kill|cannot allocate memory|node was low on memory|killed due to memory|memory pressure|memory usage.*above.*threshold',text,re.I))

def verified(j):
    rec = read(j/'retention118.json')
    k=rec['latest']
    if not (0<k<100000 and k%500==0 and k in rec['full'] and str(k) in read(j/'checkpoint-loss-history.json')):
        raise ValueError('incomplete training step')
    ck=j/'checkpoints'/f'global_step_{k}'
    info=read(ck/'size_complete.json')
    if info['step']!=k or info['stage']!=j.name or read(ck/'size_policy.json')['step']!=k:
        raise ValueError('wrong checkpoint')
    for name in ['model_state_dict/full_weights.pt','local_shard_checkpoint/checkpoint_rank_0.pt','local_shard_checkpoint/checkpoint_rank_1.pt']:
        f=ck/'actor'/name
        if f.resolve()!=f or f.stat().st_size < 1_000_000:
            raise ValueError(name)
    return k

def ready(pid):
    active=read(W/'running.json')
    return (owner(pid) and read(Z/'saved.json')['controller']==pid and active['pid']==pid
            and active['stage'] in ('gar159_train','gar159_fill') and active['cards']==[5,6]
            and not (W/'finished.json').exists() and not (Z/'159-done.json').exists())

def failure():
    error=Z/'159-error.json'
    if not error.is_file():return False
    active=read(W/'running.json')
    if error.stat().st_mtime<active['time']:return False
    launch=max(job.J.glob('launches/*'))
    log=launch/'driver.log'
    detail=read(error)['error']
    if log.is_file() and log.stat().st_mtime>=active['time']:
        with log.open('rb')as f:
            f.seek(max(0,log.stat().st_size-240000))
            detail+='\n'+f.read().decode(errors='replace')
    return memory_error(detail)

@contextlib.contextmanager
def cache(pid,folder):
    old=R/'hold.json'
    with contextlib.ExitStack() as stack:
        cached=None
        if old.is_file() and memory()['MemAvailable']>=96:
            state=read(old)
            if state.get('held') and state.get('source')==pid:
                try:
                    cached=stack.enter_context(borrow(state['lease'],folder))
                except (ValueError,OSError,KeyError):
                    pass
        write(R/'claimed.json',dict(time=time.time(),reused=bool(cached)))
        if cached:
            write(folder/'lease.json',cached)
            yield cached
        else:
            # A low-memory incident drops the pin. No second 538 GiB allocation while it is live.
            need=read(folder/'map.json')['gib']+96
            until=time.monotonic()+3600
            while memory()['MemAvailable']<need:
                if time.monotonic()>=until:raise TimeoutError('waiting for RAM')
                time.sleep(20)
            with original_lease(folder) as fresh:
                yield fresh

original_lease=job.maps159.lease

def resume(pid):
    start=verified(job.J)
    idle()
    assert shutil.disk_usage(job.J).free>22*2**30
    event=dict(time=time.time(),step=start,part=read(W/'running.json')['part'])
    with (R/'retry.json').open('x') as f:json.dump(event,f)
    original=job.run_cmd
    warm=False
    @contextlib.contextmanager
    def lease(folder):
        nonlocal warm
        with cache(pid,folder) as x:
            warm=read(R/'claimed.json')['reused']
            yield x
        warm=False
    def run(h,mode):
        if warm and mode=='fill':return 0.
        return original(h,mode)
    with patch.object(job.maps159,'lease',lease),patch.object(job,'run_cmd',run):
        job.train(32,12)
    models=job.paths()
    job.mark('evaluate',steps=[int(p.name[12:])for p in models],groups=19,episodes=3648,follow=93,lanes=24)
    cpu=job.background('reply159.py',['score',*models])
    out=job.O
    if shutil.disk_usage(G).free<45*2**30:
        out=Path.home()/'gar162-eval'/'style-selection159'
        assert shutil.disk_usage(Path.home()).free>25*2**30
        out.parent.mkdir(exist_ok=True,mode=0o700)
    assert not out.exists()
    write(G/'handoff162/evaluation-root.json',dict(path=str(out)))
    subprocess.run([PY,'-Bu',M/'resume162.py','evaluate',out,*models],cwd=B,
                   env=dict(ENV,CUDA_VISIBLE_DEVICES='5,6'),check=True)
    assert read(out/'overall.json')['episodes']==3648
    write(W/'finished.json',dict(time=time.time(),episodes=3648,follow_cpu_exit=cpu.poll(),
          selection=read(job.J/'retention118.json')['evaluation'],output=str(out)))
    write(Z/'159-done.json',dict(time=time.time(),resumed_from=start))

def main():
    caller=Path('/proc',str(os.getppid()))
    assert caller.stat().st_uid==os.getuid() and os.fsencode(M/'reB163.py') in (caller/'cmdline').read_bytes().split(b'\0')
    pid=int((caller/'stat').read_text().split(') ',1)[1].split()[1])
    if not ready(pid) or not failure() or (R/'retry.json').exists():return
    before=read(Q)
    assert before['pid']==pid and before['stage']=='gar152_train_b' and before['cards']==[5,6]
    assert (Q.parent/'owner.lock') in {f.resolve() for f in Path('/proc',str(pid),'fd').iterdir()}
    try:
        resume(pid)
    except Exception:
        write(R/'retry-error.json',dict(time=time.time(),error=traceback.format_exc()[-1200:]))
        raise
    finally:
        if read(Q).get('pid')==os.getpid():write(Q,dict(before,time=time.time()))

def test():
    pid=read(Z/'saved.json')['controller']
    assert ready(pid) and not failure()
    assert memory_error('ray.exceptions.OutOfMemoryError') and memory_error('Cannot allocate memory')
    assert not memory_error('policy mismatch') and not memory_error('No space left on device')
    k=verified(job.J)
    folder=W/'active'/f"32-{read(W/'running.json')['part']}"
    base=read(folder/'lease.json')
    with borrow(base,folder) as x:
        assert x['data'][1:]==base['data'][1:]
        bad=dict(x,sha='wrong')
        try:
            with borrow(bad,folder):raise AssertionError('invalid lease accepted')
        except ValueError:pass
    h=job.directory(32,12)
    sys.path.insert(0,str(h))
    import train142 as tr,style_data152 as ds
    j,c=tr.prepare('run')
    current=int(Path(c.runner.resume_dir).name[12:])
    assert j==job.J and current>=k and current==verified(j)
    data=ds.metadata(c)
    expected=[data.index(current*32+i) for i in range(64)]
    data.start=current*32
    assert expected==[data.index(i)for i in range(64)]
    assert c.actor.global_batch_size==32 and c.runner.save_interval==500
    print('tested',current,len(expected),x['slots'],x['gib'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='test':test()
    elif sys.argv[1]=='run':main()
