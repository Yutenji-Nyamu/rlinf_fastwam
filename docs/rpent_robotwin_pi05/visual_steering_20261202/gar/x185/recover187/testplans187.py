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
def negative():
    # Deliberately synthetic faults. These exercise only the storage contract.
    task=SimpleNamespace(take_action_cnt=0,robot=SimpleNamespace())
    for side in ['left','right']:
        setattr(task.robot,side+'_plan_path',lambda goal:{'status':'Failure'})
    rec=archive.bind(task);folder=D/'test/failure';target=folder/'plans.npz'
    task.take_action_cnt=1;task.robot.left_plan_path(np.zeros(7))
    def rejects(fn):
        try:fn()
        except (KeyError,ValueError):return True
        raise AssertionError('unexpected acceptance')
    tests={'missing_side':rejects(lambda:rec.save(target)),
           'duplicate_call':rejects(lambda:task.robot.left_plan_path(np.zeros(7)))}
    task.robot.right_plan_path(np.zeros(7));info=rec.save(target)
    assert info['failed']==2 and info['arm_samples']==0
    tests['duplicate_file']=rejects(lambda:archive.load(target,target))
    before=target.read_bytes()
    task.take_action_cnt=2
    tests['missing_step']=rejects(lambda:rec.save(target))
    tests['last_good_intact']=target.read_bytes()==before
    assert all(tests.values())
    return dict(failed_replies=info['failed'],checks=tests,synthetic=True)
if __name__=='__main__':
    save(D/'plannegative.json',negative())
    rows=[exercise(v,j)for j,v in enumerate(sorted((H/'recoverwide/frames').glob('*/plans.npz'))[:5])]
    save(D/'plancheck.json',rows)
    print(rows)
