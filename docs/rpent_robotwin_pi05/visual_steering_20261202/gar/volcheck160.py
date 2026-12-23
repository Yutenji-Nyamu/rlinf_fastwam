"""Round-trip an anonymous-download-verified episode volume through the public restore entry."""
from pathlib import Path
import os,time,json,sys,shutil,tempfile,subprocess
import numpy as np
from switch155 import G,M,B,read,write
from pack159 import groups,inspect,D,TARGET,digest
from stream160 import FIRST
from restore159 import main
def reader(folder):
    # Read uncompressed training inputs exactly as the 100k dataset will.
    sys.path.insert(0,str(G/'train159-32-12'))
    import train142 as tr,style_data152 as ds
    assert (G/'train159-32-12/style_data152.py').read_bytes()==(M/'style_data159.py').read_bytes()
    rows=groups()[FIRST]
    keys=ds.table(rows)
    src=ds.Sources(folder,rows,keys,None)
    seen=tail_tests=0
    by={}
    for p,(j,k,hide)in enumerate(keys):
        r=rows[j]
        if j not in by:by[j]=np.load(folder/r['key']/'q.npy')
        start=r['starts'][k]
        x=src[ds.RAW+p]
        assert np.array_equal(x['observation.state'].numpy(),by[j][start])
        assert x['prompt']==(r['text'] if hide else 'Style: fast. '+r['text'])
        times=np.minimum(np.arange(start+1,start+51),r['stop'])
        assert np.array_equal(x['action'].numpy(),by[j][times])
        if hide:continue
        assert all(x['observation.images.'+v].shape==(3,240,320)for v in ('cam_high','cam_left_wrist','cam_right_wrist'))
        seen+=1
        tail_tests+=int(start+50>r['stop'])
    assert seen==1544 and tail_tests==7*49
    write(folder.parent/'read.json',dict(starts=seen,variants=len(keys),tail=tail_tests,horizon=50))
def test():
    receipt=read(M/'public159.json')['files'][FIRST]
    file=TARGET/FIRST
    assert file.is_file() and not file.is_symlink() and receipt['anonymous']
    assert digest(file)==receipt['sha256'] and file.stat().st_size==receipt['bytes']
    rows=groups()[FIRST]
    assert sum(r['n']for r in rows)==1544
    index=D/'manifest159.json'
    with tempfile.TemporaryDirectory(dir=TARGET) as name:
        folder=Path(name)
        shutil.copyfile(index,folder/index.name)
        (folder/FIRST).hardlink_to(file)
        # Limit this isolated restore to the first available volume.
        write(folder/'volumes.json',dict(episodes=len(rows),index=digest(index),volumes={FIRST:dict(**receipt,episodes=[x['key']for x in rows])}))
        main(folder,folder/'readback')
        passed=[]
        for r in rows:
            path=folder/'readback/dense158'/r['key']
            assert read(path/'pass.json')==read(inspect(r)/'pass.json')
            a,b=(np.load(path/f,mmap_mode='r')for f in ('rgb.npy','q.npy'))
            assert a.shape==(r['n'],3,240,320,3)and b.shape==(r['n']+1,14)
            assert np.array_equal(b,np.load(D/'state'/(r['key']+'.npy')))
            with np.load(path/'execution.npz',allow_pickle=False)as x:
                assert np.isfinite(x['physical']).all() and x['physical'].shape==(r['n'],12)
            passed.append(dict(key=r['key'],observations=len(a),cameras=a.shape[1],stable=bool(read(path/'pass.json')['settled'])))
            del a,b
        from run152 import PY,env
        e=dict(env(G/'train159-32-12'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        subprocess.run([PY,'-Bu',M/'volcheck160.py','read',folder/'readback/dense158'],cwd=B,env=e,check=True)
        tests=read(folder/'readback/read.json')
    out=dict(time=time.time(),verified=receipt,volume=FIRST,rows=passed,comprise='one volume',frames=1544*3,
          reader=tests)
    write(M/'first160.json',out)
    print(FIRST,len(passed),out['frames'],receipt['sha256'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='read':reader(Path(sys.argv[2]))
    else:
        for _ in range(720):
            if (M/'public159.json').exists() and FIRST in read(M/'public159.json')['files']:break
            time.sleep(10)
        test()
