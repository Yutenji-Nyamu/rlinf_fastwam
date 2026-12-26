"""CPU fault injection for the real staged GAR storage entry, using temporary sparse payloads."""
import json,sys,tempfile,os,textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from budget182 import saved
from durable182 import recover
from build182 import A,deck,write,read
def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    h=deck(32,12,'budget-test')
    sys.path.insert(0,str(h))
    import storage159 as st
    assert Path(st.__file__).parent==h
    driver=(h/'train142.py').read_text()
    section=driver[driver.index('    if rc in (-9,137):'):driver.index("    if rc or not outcome")]
    for rc in (-9,137):
        try:exec(textwrap.dedent(section),dict(rc=rc))
        except RuntimeError as exc:assert str(exc)==f'GAR driver exit {rc}'
        else:raise AssertionError('missing exit before read')
    worker=(h/'train142_worker.py').read_text()
    source=worker.split('def save_checkpoint(self,save_path,step=0):')[1].split('        ckpt.save(')[0]
    rank_record=compile(textwrap.dedent('def stash(self,save_path,step):'+source),'<staged-worker>','exec')
    env={'storage':st,'Path':Path}
    exec(rank_record,env)
    name='gar182-five';keep=[200000,180000]
    st.GUIDED=name;st.EVERY=10**6
    results={}
    with tempfile.TemporaryDirectory(dir=A)as tmp:
        job=Path(tmp).resolve()/name
        st.write_json(job/'recipe.json',dict(name=name,steps=200000,retained=keep,parent='base'))
        def parts(k,complete=True):
            path=st.path(job,k)
            for r in (0,1):
                w=SimpleNamespace(job117=job,_rank=r,step117=k,loss118=[float(r)+k/10000]*500)
                env['stash'](w,path/'actor',k)
            for key in (st.WEIGHTS,*st.SHARDS):
                f=path/key;f.parent.mkdir(exist_ok=True,parents=True)
                with f.open('wb') as stream:stream.truncate(1000001)
            st.write_json(path/st.POLICY,dict(kind='full',step=k,gar_guided=True,gar_parent='base',gar_format='gar-ae-125'))
            if complete:st.write_json(path/st.FULL,dict(step=k,stage=name,bytes=sum(st.inventory(path).values()),storage='gar-ae-125'))
        def rejects():
            try:recover(job,'joint',h)
            except ValueError:return True
            raise AssertionError('bad save accepted')
        assert recover(job,'joint',h)==0
        parts(500,False)
        assert recover(job,'joint',h)==0
        parts(500)
        assert recover(job,'joint',h)==500
        results['empty_and_unpublished']=[0,0,500]
        parts(1000)
        def interrupt(path,value):
            if path.name=='retention118.json':raise InterruptedError('before pointer')
            return original(path,value)
        original=st.write_json
        with patch.object(st,'write_json',interrupt):
            try:st.commit(job,1000,0.6,keep,'base')
            except InterruptedError:pass
            else:raise AssertionError
        results['old_available_before_pointer']=saved(job,'joint')
        assert saved(job,'joint')==500 and st.check(job,500)
        loss=job/'pending182-1.json';old=read(loss)
        for key,value in (('step',500),('stage','different'),('n',499),('rank',0)):
            st.write_json(loss,{**old,key:value})
            assert rejects() and saved(job,'joint')==500
        st.write_json(loss,old)
        path=st.path(job,1000)
        marker=read(path/st.FULL)
        st.write_json(path/st.FULL,{**marker,'bytes':marker['bytes']-7})
        assert rejects()
        st.write_json(path/st.FULL,marker)
        results['invalid_rejected']=5
        assert recover(job,'joint',h)==1000 and abs(read(job/'checkpoint-loss-history.json')['1000']-.6)<1e-12
        results['recovered_after_publication']=saved(job,'joint')
        parts(1500)
        with patch.object(st,'inference_only',side_effect=InterruptedError('after pointer')):
            try:st.commit(job,1500,0.65,keep,'base')
            except InterruptedError:pass
            else:raise AssertionError
        assert recover(job,'joint',h)==1500 and st.check(job,1500) and st.check(job,1000)
        results['post_pointer']=saved(job,'joint')
        parts(2000)
        rec=st.commit(job,2000,0.7,keep,'base')
        assert saved(job,'joint')==2000 and rec['full']==[2000] and rec['inference']==[500]
        assert not st.path(job,1000).exists() and not st.path(job,1500).exists()
        results['after_next_save']=rec
    write(A/'durable-test182.json',results)
    print('PASS crash windows',results,flush=True)
if __name__=='__main__':main()
