"""Save boundary handoff on the already assigned pair. Return to the original owners in order."""
import os,sys,signal,time,subprocess,fcntl,hashlib,traceback
from pathlib import Path
from switch155 import G,M,W,B,OPS,read,write
from run152 import ENV,PY,JOBS,env,free_mib,stage
J=JOBS/'gar154-one'
Q=G.parents[1]
H=G/'handoff157'
T=OPS/'size_experiment_queue.py'
def identity():
    state=read(Q/'queue.json')
    assert state['stage']=='gar152_extend154' and state['cards']==[5,6] and Path(state['directory'])==J
    launch=max(J.glob('launches/*'))
    x=read(launch/'driver-identity.json')
    assert x['uid']==os.getuid() and x['physical_gpus']==[5,6] and x['steps']==80000
    seq=[]
    n=x['pid']
    for script in (launch/'acceptance_driver.py',G/'train154/train142.py',M/'extension154.py',M/'resume152.py',M/'run152.py',T):
        d=Path('/proc',str(n))
        assert d.stat().st_uid==os.getuid()and os.fsencode(script)in(d/'cmdline').read_bytes().split(b'\0')
        s=(d/'stat').read_text().split()
        seq.append((n,int(s[21])))
        n=int(s[3])
    assert seq[0][1]==x['start']and state['pid']==seq[2][0]
    assert Q/'owner.lock'in {f.resolve()for f in (d/'fd').iterdir()}
    return launch,seq
def validate(k):
    d=J/'checkpoints'/f'global_step_{k}'
    v=read(d/'size_complete.json')
    assert (v['step'],v['stage'],v['storage'])==(k,J.name,'gar-ae-125')
    assert read(d/'size_policy.json')['step']==k and str(k)in read(J/'checkpoint-loss-history.json')
    for name in ('model_state_dict/full_weights.pt','local_shard_checkpoint/checkpoint_rank_0.pt','local_shard_checkpoint/checkpoint_rank_1.pt'):
        assert (d/'actor'/name).stat().st_size>1000000
def bench():
    from run152 import stage
    stage('trial157',groups=2,scenes=48,lanes=24)
    for _ in range(100):
        if min(free_mib(8))>=77500:break
        time.sleep(2)
    else:raise RuntimeError('cards busy')
    subprocess.run([PY,'-Bu',M/'bench157.py','take'],env=ENV,cwd=B,check=True)
def return_queue():
    import run152
    # Keep the original continuation, high-CFG addendum and A/B sequence.
    src=(M/'resume152.py').read_text()
    src=src[:src.index("    stage('switch155'")]+src[src.index("    subprocess.run([PY,'-Bu',M/'extension154.py'"):]
    runner=M/'resume157.py'
    compile(src,str(runner),'exec')
    write(runner,src)
    def resume(dry=False):
        subprocess.run([PY,'-Bu',runner,'test'if dry else 'run'],cwd=B,check=True,
              env=dict(env(G/'train149a'),CUDA_VISIBLE_DEVICES=''if dry else '5,6'))
    run152.resume=resume
    return run152.finish
def arm():
    H.mkdir(exist_ok=True)
    launch,pids=identity()
    assert not (H/'saved.json').exists()
    use_handle=hasattr(os,'pidfd_open')and hasattr(signal,'pidfd_send_signal')
    validate(read(J/'retention118.json')['latest'])
    finish=return_queue()
    import run152
    run152.resume(True)
    subprocess.run([PY,'-Bu',M/'bench157.py','dry'],cwd=B,env=dict(ENV,CUDA_VISIBLE_DEVICES=''),check=True)
    assert (W/'careful.json').exists()and not (G/'handoff154/finished.json').exists()
    assert read(JOBS/'gar149a-one/retention118.json')['latest']==34000
    handle=os.pidfd_open(pids[0][0]) if use_handle else None
    k=read(J/'retention118.json')['latest']+500
    assert k<80000
    print('ready',k,time.ctime(),flush=True)
    if sys.argv[1]!='start':return
    while read(J/'retention118.json')['latest']<k:time.sleep(.18)
    validate(k)
    assert identity()==(launch,pids)and read(J/'retention118.json')['latest']==k
    with (launch/'driver.log').open('rb')as f:
        import re
        f.seek(-50000,2)
        step=int(re.findall(rb'([0-9]+)/80000 [^\n\r]*?train/loss=',f.read())[-1])
    assert k-1<=step<=k+5
    write(H/'saved.json',dict(step=k,ts=time.time(),driver=pids[0][0]))
    if handle is not None:signal.pidfd_send_signal(handle,signal.SIGTERM)
    else:
        assert identity()==(launch,pids)
        os.kill(pids[0][0],signal.SIGTERM)
    print('saved',k,time.ctime(),flush=True)
    with (Q/'owner.lock').open('a')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        try:
            assert read(launch/'outcome.json')['cleanup_completed']
            assert read(J/'retention118.json')['latest']==k
            bench()
        except Exception:
            traceback.print_exc()
        finally:
            write(H/'resume.json',dict(step=k,ts=time.time()))
            print('resume',k,time.ctime(),flush=True)
            finish()
    os.execve(PY,[str(PY),'-uB',str(T)],ENV)
if __name__=='__main__':arm()
