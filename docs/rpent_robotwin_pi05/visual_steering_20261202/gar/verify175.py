"""Check the next dataset in isolation with GAR 174's dual arm reader, including all tail windows."""
from build174 import T,M,W,read
import sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(T))
import style_data152 as ds
from pool175 import D,R,O
def run():
    doc=read(O/'pool-next175.json')
    rows=doc['additions']
    info=read(D/'manifest159.json')
    assert ds.table(info+rows)[:len(ds.table(info))]==ds.table(info)
    source=ds.Sources(R/'newpool173',rows,ds.table(rows),None)
    count=0;valid=0
    for row in rows:
        q=np.load(R/'newpool173'/row['key']/'q.npy')
        n=row['stop']
        for t in row['starts']:
            b=source[ds.RAW+count]
            length=min(100,n-t)
            a=b['action'].numpy()
            assert b['prompt']==row['text'] and np.array_equal(b['observation.state'].numpy(),q[t])
            assert a.shape==(100,14) and np.array_equal(a[:length],q[t+1:t+1+length])
            assert np.all(a[length:]==q[-1])
            assert all(tuple(b['observation.images.'+v].shape)==(3,240,320) for v in ('cam_high','cam_left_wrist','cam_right_wrist'))
            count+=1;valid+=length
    assert len(source)-ds.RAW==count==1349
    print('read_ok',count,valid,len(ds.table(info+rows))+ds.NEW,flush=True)
if __name__=='__main__':run()
