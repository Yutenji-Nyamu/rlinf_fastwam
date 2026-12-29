"""One-time handoff after a completed yield, retaining the original queue owner's lock."""
from pathlib import Path
import fcntl, hashlib, json, os, signal, subprocess, sys, time
from unittest.mock import patch
from dispatch186 import A, X, Z, H, guard, note, proc, s, read, save
import job186


def verify(lease,old):
    guard(lease)
    path=proc(old['pid'], X/'dispatch186.py',1)
    assert path.stat().st_ino==old['inode'] and 'T (stopped)' in (path/'status').read_text()
    child=Path('/proc',str(old['worker']))
    status=(child/'status').read_text()
    assert 'Z (zombie)' in status and int(status.split('PPid:')[1].split()[0])==old['pid']
    assert any((Z/'extension.lock').samefile(f) for f in (path/'fd').iterdir())


def ready(slot):
    # The only allowed shared device is our own single RPent scene on card 6.
    rows=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used',
              '--format=csv,noheader,nounits'],text=True)
    mem=dict(tuple(map(int,row.split(','))) for row in rows.strip().splitlines())
    if mem[5]>=512:return False
    if mem[6]<512:return True
    if mem[6]>8192 or not slot:return False
    p=Path('/proc',str(slot['pid']))
    if not p.exists() or p.stat().st_ino!=slot['inode'] or p.stat().st_uid!=os.getuid():return False
    if b'live=True\ngpu=6' not in (p/'cmdline').read_bytes():return False
    rows=subprocess.check_output(['nvidia-smi','-i','6','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    return set(map(int,rows.split()))=={slot['pid']}


def main():
    import statistics
    meta=read(Z/'switch186.json')
    lease=read(Z/'lease.json')
    verify(lease,meta)
    for name,sha in read(Z/'ready.json').items():
        assert hashlib.sha256((X/name).read_bytes()).hexdigest()==sha,name
    assert read(Z/'recipe0/run/yielded.json')['step']==2500
    assert read(Z/'recipe15/run/yielded.json')['exit']==75
    assert not (Z/'request-yield').exists()
    probe=read(Z/'calibration186.json')
    assert probe['weights']==[.75,.3] and len(probe['rows'])==4
    print('median gradients',[(k,statistics.median(r[k]['ratio'] for r in probe['rows']))
         for k in ('relative','space')],flush=True)
    assert read(H/'pi185/ordered185.json')['state']=='resident'
    os.environ.update(CUDA_VISIBLE_DEVICES='5,6',X186_EXTERNAL_PIN='1',GAR185_HOME=str(H),
        GAR185_LABELS=str(Path.home()/'gar183/omni185-fp16'),X186_SEM_RATE='0.5',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1')
    def idle():
        verify(lease,meta)
        while not ready(meta['scene']):
            time.sleep(3)
            verify(lease,meta)
    note('corrected-wait',role='X186',pid_owner=lease['owner'])
    with patch.object(s,'idle',idle):
        idle()
        if not (Z/'probe-v3.json').exists():
            note('corrected-probe',loader='prefetch')
            data=job186.run('probe','prefetch')
            assert data['passed'] and data['batch']==256
            assert all(len(r['steps'])==16 for r in data['ranks'])
            save(Z/'probe-v3.json',data)
        note('corrected-job',relative=.75,loader='prefetch',worker=os.getpid())
        job186.main()
    done=read(Z/'eval/done186.json')
    assert done['rollouts']==1200 and done['outputs']==3215
    verify(lease,meta)
    # A yielded child's nonzero exit is expected. Its dispatcher owns the
    # original wrapper release. Return control only after all new scores exist.
    os.kill(meta['pid'],signal.SIGCONT)
    for _ in range(60):
        if (Z/'returned.json').exists():break
        time.sleep(1)
    assert (Z/'returned.json').exists()
    note('corrected-complete',rollouts=1200,groups=778,outputs=3215)


if __name__=='__main__':
    with (Z/'restart186.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
