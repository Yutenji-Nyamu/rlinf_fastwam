"""Arm once, only at a fully rotated A checkpoint. The normal owner restores its entry before dispatch."""
from pathlib import Path
import os,sys,json,time,re,signal,subprocess,hashlib
if not hasattr(os,'pidfd_open'):
    os.execve('/usr/bin/python3',['python3','-Bu',__file__,*sys.argv[1:]],dict(os.environ))
M=Path(__file__).resolve().parent
G=M.parent
B=G.parents[2]
Q=G.parents[1]
OPS=B/'ops'
W=G/'handoff152'
W.mkdir(exist_ok=True)
T=OPS/'size_experiment_queue.py'
read=lambda p:json.loads(p.read_bytes())
def store(p,b):
    q=p.with_suffix('.152tmp')
    with q.open('xb')as f:f.write(b);f.flush();os.fsync(f.fileno())
    os.replace(q,p)
def state():
    st=read(Q/'queue.json')
    assert st['stage']=='gar149_train_a' and st['cards']==[5,6]
    job=Path(st['directory'])
    assert job.name=='gar149a-one'and job.parent.name=='cabinet-clean-192'
    launch=max(job.glob('launches/*'))
    info=read(launch/'driver-identity.json')
    assert info['uid']==os.getuid() and info['physical_gpus']==[5,6] and info['steps']==50000
    pid=info['pid']
    def data(p):
        d=Path('/proc')/str(p)
        assert d.stat().st_uid==os.getuid()
        f=(d/'stat').read_text().split()
        return int(f[3]),int(f[21]),(d/'cmdline').read_bytes().split(b'\0')
    parent,start,args=data(pid);ctl,t,v=data(parent);_,z,k=data(ctl)
    assert info['start']==start and os.fsencode(launch/'acceptance_driver.py')in args
    assert os.fsencode(G/'train149a/train142.py')in v and ctl==st['pid'] and os.fsencode(M/'gate149.py')in k
    assert not (G/'handoff149/exit.json').exists()
    assert (Q/'owner.lock')in {p.resolve()for p in (Path('/proc')/str(ctl)/'fd').iterdir()}
    return job,launch,pid,start,ctl,z
def valid(job,k):
    folder=job/'checkpoints'/f'global_step_{k}'
    ok=read(folder/'size_complete.json')
    assert (ok['stage'],ok['step'],ok['storage'])==('gar149a-one',k,'gar-ae-125')
    assert read(folder/'size_policy.json')['step']==k and str(k)in read(job/'checkpoint-loss-history.json')
    for f in ['model_state_dict/full_weights.pt',*(f'local_shard_checkpoint/checkpoint_rank_{i}.pt'for i in range(2))]:
        assert (folder/'actor'/f).stat().st_size>1000000
def arm():
    ident=state()
    job,launch,pid,start,ctl,z=ident
    k=read(job/'retention118.json')['latest']
    valid(job,k)
    assert T.is_file()and not T.is_symlink()and T.stat().st_uid==os.getuid()
    assert not (W/'saved.json').exists()
    original=T.read_bytes()
    hook="""            # Single handoff for the currently saved GAR A driver only.
            gar152 = STATE/'cabinet-priority/gar117/handoff152'
            if (gar152/'saved.json').exists() and not (gar152/'entered.json').exists():
                import hashlib
                receipt152=read(gar152/'saved.json')
                old152=(gar152/'owner-original.py').read_bytes()
                assert hashlib.sha256(old152).hexdigest()==receipt152['original']
                assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==receipt152['patched']
                restore152=Path(__file__).with_suffix('.152-original')
                restore152.write_bytes(old152)
                os.replace(restore152,Path(__file__))
                save(gar152/'entered.json',dict(time=time.time(),pid=os.getpid()))
                with (gar152/'session.log').open('ab')as console152:
                    subprocess.run([PY,'-Bu',gar152.parent/'review146/run152.py','go'],cwd=B,env=dict(os.environ,CUDA_VISIBLE_DEVICES='5,6'),stdout=console152,stderr=subprocess.STDOUT,check=True)
"""
    key='        try:\n            run()\n'
    assert original.decode().count(key)==1
    new=original.decode().replace(key,'        try:\n'+hook+'            run()\n').encode()
    compile(new,str(T),'exec')
    assert 'PY =' in original.decode()
    from capture152 import recipes
    assert len(recipes())==110
    subprocess.run([sys.executable,'-Bu',M/'run152.py','test'],check=True,cwd=B)
    print('checked 152',ident,k,time.ctime(),flush=True)
    if sys.argv[1]=='check':return
    assert sys.argv[1]=='start'
    handle=os.pidfd_open(pid)
    k=read(job/'retention118.json')['latest']+500
    assert k<=49000
    print('wait',k,flush=True)
    while read(job/'retention118.json')['latest']<k:
        time.sleep(.2)
        assert Path('/proc',str(pid)).exists()
    valid(job,k)
    assert state()==ident and read(job/'retention118.json')['latest']==k and T.read_bytes()==original
    with (launch/'driver.log').open('rb')as f:
        f.seek(-50000,2)
        progress=re.findall(rb'([0-9]+)/50000 [^\n\r]*?train/loss=',f.read())
    assert k-1<=int(progress[-1])<=k+5
    store(W/'owner-original.py',original)
    ticket=dict(time=time.time(),pid=pid,start=start,controller=ctl,step=k,launch=str(launch),
        original=hashlib.sha256(original).hexdigest(),patched=hashlib.sha256(new).hexdigest())
    store(W/'saved.json',json.dumps(ticket).encode())
    try:
        store(T,new)
        signal.pidfd_send_signal(handle,signal.SIGTERM)
    except BaseException:
        if T.read_bytes()==new:store(T,original)
        raise
    print('A saved',k,'normal cleanup requested',flush=True)
if __name__=='__main__':arm()
