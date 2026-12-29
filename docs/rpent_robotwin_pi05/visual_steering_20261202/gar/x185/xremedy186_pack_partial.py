"""Salvage checksum-verified complete camera triplets from an interrupted 185 recorder."""
import sys, os, hashlib, subprocess
from pathlib import Path
import xremedy186_pack as pack

def salvage(folder):
    from frames182 import Tape,Pixels
    import numpy as np
    pack.np=np
    import zstandard as z
    key=folder.name
    control=pack.DEST/'control'/key
    meta=pack.read(control/'ready.json')
    target=pack.DEST/'partial'/key
    existing=target/'incomplete.json'
    if existing.exists():return pack.read(existing)
    if (folder/'pass.json').exists():return None
    source=folder/'rgb.tmp'
    before=source.stat().st_size
    tape=Tape(target)
    try:
        with source.open('rb')as fd:
            while fd.tell()<before:
                pos=fd.tell()
                blob=fd.read(1024*1024)
                assert z.get_frame_parameters(blob).has_checksum
                dec=z.ZstdDecompressor().decompressobj()
                frame=dec.decompress(blob)
                if not dec.eof:break
                used=len(blob)-len(dec.unused_data)
                assert used>0
                arr=np.frombuffer(frame,dtype='u1').reshape(3,240,320,3)
                assert np.ptp(arr,axis=(1,2,3)).min()>0
                tape.take(blob=blob[:used],hashcode=hashlib.blake2b(frame,digest_size=16).digest())
                fd.seek(pos+used)
        receipt=tape.finish()
    finally:tape.f.close()
    assert source.stat().st_size==before
    n=receipt['frames'];cut=meta['cut']
    assert 0<n<meta['n']
    checks=np.load(target/'views.npy')
    rgb=Pixels(target)
    try:
        for j in range(n):assert hashlib.blake2b(rgb[j],digest_size=16).digest()==checks[j].tobytes()
    finally:rgb.close()
    exact=pack.load(control/'execution.npz')
    labels=pack.load(control/'xlabels.npz')
    starts=np.arange(cut,n)
    assert np.array_equal(starts,labels['steps'][:len(starts)])
    np.savez_compressed(target/'samples.npz',frame=starts,state=exact['q'][starts],
        robot=exact['robot'][starts],world=exact['w'][starts],label_id=starts-cut,
        valid=labels['valid'][:len(starts)],proprio20=labels['proprio20'][:len(starts)])
    doc=dict(**receipt,key=key,cut=cut,total=meta['n'],starts=starts.tolist(),admitted=False,
           complete=False,skipped_bytes=before-receipt['bytes'],pending='full camera calibration and remainder')
    pack.save(existing,doc)
    return doc
if __name__=='__main__':
    if len(sys.argv)==1:
        from cpu import AP,B,cfg
        with (pack.DEST/'worker.lock').open('a+')as f:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            subprocess.run([AP,'-Bu',str(Path(__file__).resolve()),'cpu'],env=dict(cfg,OMP_NUM_THREADS='1',
              OPENBLAS_NUM_THREADS='1'),cwd=B/'rpent',check=True)
    else:
        assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['VK_DRIVER_FILES']=='/dev/null'
        for path in (pack.DEST/'frames').glob('*/rgb.tmp'):print(salvage(path.parent))
