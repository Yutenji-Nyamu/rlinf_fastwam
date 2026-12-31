"""Audit new recovery targets with the registered pi joint loader. CPU, no optimization."""
from pathlib import Path
import os,sys,subprocess,json
W=Path(__file__).resolve().parent
R=W.parent/'work187'
sys.path.insert(0,str(R))
import deck187 as old
h=old.H/'pool188/full'
labels=Path.home()/'gar183/pool188/full'
if __name__=='__main__' and len(sys.argv)==1:
    from production185 import PY,B
    env=dict(old.env(''),GAR185_HOME=str(h),GAR185_LABELS=str(labels))
    subprocess.run([PY,'-Bu',__file__,'read'],cwd=B,env=env,check=True)
elif __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    sys.path.insert(0,str(old.D))
    import train142,torch
    from style_data152 import Sources,table
    import pi_labels187,numpy as np
    rows=old.read(h/'joint185/dense158/manifest159.json')
    starts=np.load(h/'x186/lookup.npy',mmap_mode='r')
    assert starts.shape[0]==857843+5497 and len(rows)+108==3011
    source=Sources(rows,table(rows),None)
    cells=pi_labels187.Reader(h,labels)
    assert len(cells.slot)==656531 and cells.slot.min()>=0
    assert all(f.resolve().stat().st_dev==Path.home().stat().st_dev for f in labels.glob('keys-*.safetensors'))
    added=np.arange(857843,len(starts))
    assert np.array_equal(cells.bridge.current[added],starts[added,3])
    ks=[]
    for ep in range(2981,3011):
        r=rows[ep-108]
        assert r['prefix_type']=='pi187_astra_issued'
        steps=added[starts[added,0]==ep]
        assert starts[steps,1].tolist()==list(range(r['cut'],r['stop']))
        with np.load(Path(r['folder'])/'execution.npz')as f:
            data,q=f['act'],f['q']
            for k in (steps[0],steps[len(steps)//2],steps[-1]):
                offset=starts[k,1]
                item=source[k-20080]
                y=data[np.minimum(offset+np.arange(160),r['stop']-1)]
                assert np.array_equal(item['action'].numpy(),y.astype('f4'))
                assert np.array_equal(item['observation.state'].numpy(),q[offset].astype('f4'))
                ks.append(k)
    for batch in np.array_split(np.array(ks),6):
        y=cells(batch)
        assert y['visible'][:,0].all() and torch.isfinite(y['features']).all()
        assert np.array_equal(y['start'].numpy(),starts[batch,1])
    rec=dict(joint_windows=len(ks),new_episodes=30,starts=656531,checked_ids=len(added),labels=len(cells.slot),shards=len(cells.parts))
    old.write(h/'pi-read188.json',rec)
    print(rec)
