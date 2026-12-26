"""Verify 90k and previous additions through the actual H100 reader. No training or global mutation."""
from pathlib import Path
import os,sys,json,subprocess
Z=Path(__file__).resolve().parent
M=Z.parent
G=M.parent
def read(f):return json.loads(f.read_bytes())
def verify():
    import numpy as np
    import train142  # installs the deployed runtime paths before resolving label114
    import style_data152 as ds
    assert Path(ds.__file__).resolve().parent == G/'train174-32-12'
    data=read(Z/'pool-next180.json')
    parent=read(M/'dense158/manifest159.json')
    rows=data['additions']
    assert len(rows)==28
    assert ds.table(parent+rows)[:len(ds.table(parent))]==ds.table(parent)
    starts=valid=0
    for folder,extra in ((M/'round173/newpool173',rows[:9]),(Z/'newpool180',rows[9:])):
        source=ds.Sources(folder,extra,ds.table(extra),None)
        i=0
        for r in extra:
            q=np.load(folder/r['key']/'q.npy')
            n=r['stop']
            for t in r['starts']:
                row=source[ds.RAW+i];i+=1
                assert row['prompt']==r['text'] and np.array_equal(row['observation.state'].numpy(),q[t])
                command=row['action'].numpy()
                k=min(100,n-t)
                assert command.shape==(100,14) and np.array_equal(command[:k],q[t+1:t+k+1])
                assert (command[k:]==q[-1]).all()
                assert all(tuple(row['observation.images.'+v].shape)==(3,240,320)for v in ('cam_high','cam_left_wrist','cam_right_wrist'))
                valid+=k
        assert len(source)-ds.RAW==i
        starts+=i
    assert starts==4176 and starts+116079==data['summary']['starts']
    report=dict(added_episodes=len(rows),windows=starts,valid_actions=valid,
                all_starts=starts+116079,active_run_unchanged=True)
    (Z/'repair180_reader.json').write_text(json.dumps(report))
    print(report)
if __name__=='__main__':
    if len(sys.argv)>1:
        verify()
    else:
        sys.path.insert(0,str(M))
        from run152 import PY,env,B
        settings=dict(env(G/'train174-32-12'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        subprocess.run([PY,'-Bu',__file__,'run'],cwd=B,env=settings,check=True)
