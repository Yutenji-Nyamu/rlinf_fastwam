"""CPU regression on archived real solver replies and a failed plan; read back exact arrays."""
from cohort187 import *
from types import SimpleNamespace
import numpy as np
import plans187 as archive
def exercise(src,tag):
    data=archive.load(src)
    receipt=archive.check(data)
    assert receipt['first']==1
    task=SimpleNamespace(take_action_cnt=0,robot=SimpleNamespace())
    def fetch(side):
        def lookup(goal):
            k=archive._root(side,task.take_action_cnt)
            assert np.array_equal(data[k+'request'],goal)
            ans=dict(status=data[k+'status'].item())
            if ans['status']=='Success':
                ans.update(position=data[k+'position'].copy(),velocity=data[k+'velocity'].copy())
            return ans
        setattr(task.robot,side+'_plan_path',lookup)
    for s in ['left','right']:fetch(s)
    recorder=archive.bind(task)
    assert archive.bind(task)is recorder
    p=D/'test'/str(tag)
    files=[]
    for i in range(1,receipt['last']+1):
        task.take_action_cnt=i
        for side in ['left','right']:
            k=archive._root(side,i)
            action=data[k+'request'].copy()
            out=getattr(task.robot,side+'_plan_path')(action)
            if out['status']=='Success':
                assert np.array_equal(out['position'],data[k+'position'])
                out['position'].fill(0)
        if i in (receipt['last']//2,receipt['last']):
            files.append(p/f'{i}.npz');recorder.save(files[-1])
    again=archive.load(*files)
    assert set(again)==set(data)
    assert all(data[k].tobytes()==again[k].tobytes()or np.array_equal(data[k],again[k])for k in data)
    return receipt
if __name__=='__main__':
    rows=[exercise(v,j)for j,v in enumerate(sorted((H/'recoverwide/frames').glob('*/plans.npz'))[:5])]
    save(D/'plancheck.json',rows)
    print(rows)
