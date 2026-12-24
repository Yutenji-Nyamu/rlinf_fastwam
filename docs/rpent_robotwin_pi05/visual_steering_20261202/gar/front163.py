"""Prioritize 159 at a verified B save. Keep both old evaluation sets, optimizer and sample order."""
from pathlib import Path
import os,sys,time,subprocess,signal,fcntl,re,traceback,shutil
from switch155 import M,G,B,OPS,read,write
from run152 import ENV,PY,JOBS,env,stage,candidates,matrix
from handoff158 import Q,chain,sha,idle,D
import resume162 as old,recap163
H=G/'handoff163'
J=JOBS/'gar149b-one'
T=OPS/'size_experiment_queue.py'
def identify():
    q=read(Q)
    assert q['stage']=='gar152_train_b' and q['cards']==[5,6]
    path=max(J.glob('launches/*'))
    x=read(path/'driver-identity.json')
    assert x['uid']==os.getuid() and x['physical_gpus']==[5,6] and x['steps']==50000
    seq=chain(x['pid'],[path/'acceptance_driver.py',G/'train149b/train142.py',M/'gate157.py'])
    assert seq[0][1]==x['start'] and q['pid']==seq[-1][0]
    return path,seq
def validate(k):
    p=J/'checkpoints'/f'global_step_{k}'
    assert 0<k<50000 and k%500==0 and read(J/'retention118.json')['latest']==k
    s=read(p/'size_complete.json')
    assert (s['step'],s['stage'],s['storage'])==(k,J.name,'gar-ae-125')
    assert read(p/'size_policy.json')['step']==k and str(k)in read(J/'checkpoint-loss-history.json')
    for name in ('model_state_dict/full_weights.pt','local_shard_checkpoint/checkpoint_rank_0.pt','local_shard_checkpoint/checkpoint_rank_1.pt'):
        f=p/'actor'/name
        assert f.resolve()==f and f.stat().st_size>1000000
def resume(test=False):
    subprocess.run([PY,'-Bu',M/'reB163.py','test' if test else 'run'],cwd=B,check=True,
        env=dict(env(G/'train149b'),CUDA_VISIBLE_DEVICES='' if test else '5,6'))
def finish(k):
    idle()
    validate(k)
    stage('train_b',target=50000,starts=20080,resume=k)
    write(H/'return.json',dict(time=time.time(),step=k))
    resume()
    paths=candidates(J)
    stage('eval_b',groups=19,candidates=[int(p.name[12:]) for p in paths],episodes=3648)
    matrix('b',paths,'select')
    result=read(G/'one-selection149b/overall.json')
    assert result['episodes']==3648 and result['groups']==19
    write(G/'handoff149/b.json',dict(time=time.time(),report=result))
    write(H/'b-finished.json',dict(time=time.time()))
    if read(M/'panel150.json')['stage']=='queued':
        try:old.supplement(read(Q))
        except Exception:traceback.print_exc()
    write(H/'finished.json',dict(time=time.time(),panel=read(M/'panel150.json')['stage']))
def main():
    assert __debug__ and T.is_file()
    H.mkdir(exist_ok=True,mode=0o700)
    assert H.resolve()==H and not (H/'saved.json').exists()
    q=old.verify('gar152_train_b')
    orig=read(old.H/'queued.json')
    before=old.H/'eval142.before'
    assert q['pid']==orig['owner'] and sha(old.E)==orig['active'] and sha(before)==orig['before']
    assert sha(M/'resume162.py')==orig['entry'] and not old.job.J.exists()
    assert not (D/'pause').exists() and (G/'handoff149/a.json').exists()
    path,ids=identify()
    validate(read(J/'retention118.json')['latest'])
    resume(True)
    check=recap163.check()
    assert check['free_gib']>check['extra_gib']+27
    fd=os.pidfd_open(ids[0][0]) if hasattr(os,'pidfd_open') and hasattr(signal,'pidfd_send_signal') else None
    k=read(J/'retention118.json')['latest']+500
    assert k<50000
    plan=dict(time=time.time(),step=k,batch=32,layers=12,cards=[5,6],snapshot=check,
              order=['B_save','RGB','B32_probe12','GAR159_100000','eval159_19_follow93','B_resume','B_eval19','supplement_4_3'])
    print(time.ctime(),'ready',plan,flush=True)
    if sys.argv[1]!='start':return
    write(H/'armed.json',plan)
    while read(J/'retention118.json')['latest']<k:time.sleep(.2)
    validate(k)
    assert identify()==(path,ids) and sha(old.E)==orig['active']
    with (path/'driver.log').open('rb')as log:
        log.seek(max(0,os.fstat(log.fileno()).st_size-120000))
        step=int(re.findall(rb'([0-9]+)/50000 [^\r\n]*?train/loss=',log.read())[-1])
    assert k-1<=step<=k+5
    write(H/'saved.json',dict(time=time.time(),step=k,driver=ids[0][0],controller=os.getpid()))
    if fd is not None:
        signal.pidfd_send_signal(fd,signal.SIGTERM);os.close(fd)
    else:
        assert identify()==(path,ids)
        os.kill(ids[0][0],signal.SIGTERM)
    print('saved',time.ctime(),k,flush=True)
    with (Q.parent/'owner.lock').open('a')as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        assert read(path/'outcome.json')['cleanup_completed']
        validate(k)
        assert sha(old.E)==orig['active'] and sha(before)==orig['before']
        write(old.E,before.read_text())
        assert sha(old.E)==orig['before']
        write(old.H/'replaced163.json',dict(time=time.time(),step=k))
        try:
            idle()
            old.recap162=recap163
            old.first()
            write(H/'159-done.json',dict(time=time.time()))
        except BaseException:
            write(H/'159-error.json',dict(time=time.time(),error=traceback.format_exc()[-1800:]))
            traceback.print_exc()
        finish(k)
    os.execve(PY,[str(PY),'-Bu',str(T)],ENV)
if __name__=='__main__':
    if not os.path.samefile(sys.executable,PY):
        os.execve(PY,[str(PY),'-Bu',__file__,sys.argv[1]],dict(ENV,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(OPS)))
    main()
