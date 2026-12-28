"""Test rolling retention and recovery in a temporary job with sparse files only."""
import os,sys,tempfile,json,math
from pathlib import Path
from unittest.mock import patch
from production185 import D,job,J,P,read,durable185,environment,B,PY
import subprocess

def run():
    sys.path[:0]=[str(D),str(B/'training')]
    import storage159 as st
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and Path(st.__file__).parent==D
    keep=[125000,112500]
    edges=read(J/'draws64.json')['edges']
    with tempfile.TemporaryDirectory(dir=P) as folder:
        root=Path(folder).resolve()/job.name
        st.GUIDED=job.name
        st.EVERY=1000000
        st.write_json(root/'recipe.json',dict(name=root.name,steps=125000,retained=keep,parent='base'))
        def saved():return durable185.saved(root)
        def recover():return durable185.recover(root,'joint',D)
        assert recover()==0
        for k in range(500,125001,500):
            path=st.path(root,k)
            for f in (st.WEIGHTS,*st.SHARDS):
                t=path/f
                t.parent.mkdir(exist_ok=True,parents=True)
                with t.open('xb')as out:out.truncate(1000001)
            st.write_json(path/st.POLICY,dict(kind='full',step=k,gar_guided=True,gar_parent='base',gar_format='gar-ae-125'))
            if k==500:assert recover()==0
            st.write_json(path/st.FULL,dict(step=k,stage=root.name,bytes=sum(st.inventory(path).values()),storage='gar-ae-125'))
            loss=abs(k-107500)/125000+.1
            if k in (500,1000,4000,100000,125000):
                for r in (0,1):st.write_json(root/f'pending182-{r}.json',dict(rank=r,stage=root.name,step=k,n=500,total=loss*500))
                if k==1000:
                    original=st.write_json
                    def interrupt(path,value):
                        if path.name=='retention118.json':raise InterruptedError('fixture')
                        return original(path,value)
                    with patch.object(st,'write_json',interrupt):
                        try:st.commit(root,k,loss,keep,'base')
                        except InterruptedError:pass
                        else:raise AssertionError
                    assert saved()==500
                assert recover()==k
            else:st.commit(root,k,loss,keep,'base')
            assert saved()==k
            if k in edges:assert recover()==k
            if k==100500:assert not st.path(root,100000).exists()
        final=read(root/'retention118.json')
        assert final['evaluation']==[125000,107500,112500] and final['full']==[125000]
    print(json.dumps(dict(sparse_fixture=True,boundaries=len(edges)-1,saves=250,interrupted_before_pointer=True,
        missing_completion_rejected=True,midterm=False,fixed=keep,fixture_lowest=107500,latest=final['latest'])))
if __name__=='__main__':run()
