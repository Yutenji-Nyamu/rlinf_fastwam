"""Replace the retired X186 job. Wait for the sealed five-task deck, start at
zero, then evaluate 5 x 48 x 5 and the unchanged follow set. Keep the existing
GPU reservation until the completed scores are physically present.
"""
from pathlib import Path
import fcntl,hashlib,json,os,signal,subprocess,sys,time
P=Path(__file__).resolve().parent
OLD=P.parent/'x186'
sys.path.append(str(OLD))
from restart186 import verify,ready
from dispatch186 import H, Z as previous, note, read,save, s, guard
import job186 as job
import buckets186
out=H/'poolplus186/full/x186'
lease=read(previous/'lease.json')
meta=read(previous/'switch186.json')

def check():
    verify(lease,meta)
    assert read(previous/'run/yielded.json')['exit']==75
    assert not (previous/'returned.json').exists()
    assert not (out/'request-yield').exists()

def progress(phase,**fields):
    note('poolplus-'+phase,root=str(out),worker=os.getpid(),**fields)

def idle():
    check()
    while not ready(None):
        time.sleep(4)
        check()

def full():
    receipt=out/'ready_poolplus.json'
    while not receipt.exists():
        check()
        time.sleep(5)
    audit=read(receipt)
    assert audit['passed'] and audit['episodes']==2923 and audit['starts']==640086
    assert audit['added']==124 and audit['added_starts']==22402
    assert audit['new_action_source']=='issued' and audit['checked_issued_pairs']==124
    assert audit['checked_labels']==372 and audit['teacher_keys']==audit['starts']
    assert audit['added_draws'] and audit['added_in_probe']
    assert audit['draws']==read(out/'prepared.json')['draws']
    assert (out/'base').samefile(previous/'base')
    assert not (out/'run/latest.json').exists() and not list((out/'run').glob('step-*.pt'))
    return audit

def main():
    check()
    os.environ.update(CUDA_VISIBLE_DEVICES='5,6',X186_POOLSET='full',
        X186_EXTERNAL_PIN='1',X186_SEM_RATE='0.5',X185_LOADER='prefetch',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',
        GAR185_HOME=str(out.parent),GAR185_LABELS=str(Path.home()/'gar183/poolplus186/full'))
    progress('await-deck')
    audit=full()
    progress('await-devices',episodes=audit['episodes'],added=audit['added'])
    idle()
    job.Z,job.X=out,P
    s.idle=idle
    save(out/'lease.json',lease)
    save(out/'sources-run.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in P.glob('*.py')})
    progress('benchmark')
    with (out/'bench.log').open('ab') as log:
        cfg=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8')
        rc=subprocess.call([sys.executable,'-Bu',str(P/'benchtrain186.py'),'probe'],
                            env=cfg,cwd=P,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    if rc:
        # A proposed speed change must not block the verified production path.
        progress('prefetch-probe',bench_exit=rc)
        doc=job.run('probe','prefetch')
        assert doc['passed'] and doc['batch']==256
        choice=dict(loader='prefetch',bench_exit=rc)
    else:
        choice=buckets186.choose(out)
    save(out/'choice.json',choice)
    progress('train',loader=choice['loader'],start=0,planned=30000,relative=.75,space=.30)
    job.main()
    done=read(out/'eval/done186.json')
    assert done['rollouts']==1200 and done['outputs']==3215 and done['groups']==778
    check()
    os.kill(meta['pid'],signal.SIGCONT)
    for _ in range(60):
        if (previous/'returned.json').exists():break
        time.sleep(1)
    assert (previous/'returned.json').exists()
    progress('completed',rollouts=1200,groups=778,outputs=3215)

if __name__=='__main__':
    with (previous/'restart186.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception as exc:
            progress('error',exception=repr(exc)[-300:])
            raise
