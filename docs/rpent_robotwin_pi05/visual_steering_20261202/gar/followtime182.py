"""Measure the existing CPU probes sequentially and concurrently, same model and same inputs."""
from concurrent.futures import ThreadPoolExecutor
import os,time,resource
import numpy as np
from follow182 import launch,W,read,write,JOBS

def measure():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    folder=W/'compare182/follow-test'
    folder.mkdir(exist_ok=False)
    ck=JOBS/'gar182-five/checkpoints'
    steps=[100000,99500,100000]
    result={}
    for width in (1,3):
        root=folder/str(width)
        root.mkdir()
        def one(i):
            launch(ck/f'global_step_{steps[i]}',root/f'{i}.json','joint',True)
        start=time.monotonic()
        with ThreadPoolExecutor(width)as pool:list(pool.map(one,range(3)))
        result[str(width)]=round(time.monotonic()-start,2)
    count=0
    for i in range(3):
        left,right=[folder/str(k)/f'{i}.json' for k in (1,3)]
        assert read(left)==read(right) and read(left)['groups']==3
        with np.load(left.with_suffix('.npz'))as a,np.load(right.with_suffix('.npz'))as b:
            assert a.files==b.files
            for k in a.files:
                assert a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and a[k].tobytes()==b[k].tobytes()
                count+=1
    result.update(groups=9,outputs=count,peak_child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    print(result,flush=True)
    write(folder/'matched.json',result)
if __name__=='__main__':measure()
