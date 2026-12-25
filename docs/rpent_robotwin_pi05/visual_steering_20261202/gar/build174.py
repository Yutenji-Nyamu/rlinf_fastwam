"""Build an isolated H100 deployment from the frozen GAR170 source. No mutation of 170."""
from pathlib import Path
import os,sys,json,shutil,hashlib,subprocess
from switch155 import M,G,B,read,write
from run152 import PY,ENV,env,JOBS
T=G/'train174-32-12'
A=G/'train170-32-12'
W=G/'handoff174'
J=JOBS/'gar174-one'
def put(path,s):
    compile(s,str(path),'exec')
    write(path,s)
def edit(s,a,b):
    if s.count(a)!=1:raise ValueError((a,s.count(a)))
    return s.replace(a,b)
def span(s,a,b,v):
    i=s.index(a);return s[:i]+v+s[s.index(b,i):]
def make():
    assert not J.exists()
    for f in (W,T):
        f.mkdir(exist_ok=True)
        assert f.resolve()==f
    for f in A.iterdir():
        if f.suffix=='.py' or f.name in ['mix143.json','label114.json','pool140d_labels.json']:
            shutil.copy2(f,T/f.name)
    shutil.copyfile(M/'guide174.py',T/'guide174.py')
    def src(name):return (A/name).read_text().replace('gar170-one','gar174-one').replace('handoff170','handoff174')
    s=src('train142.py').replace('Sft170_','Sft174_')
    s=edit(s,'    a.gar_parent=str(raw)',"""    assert a.model.model_path==a.size_original_model
    a.gar_parent=a.model.model_path
    a.model.num_action_chunks=100
    with open_dict(a.model.openpi):
        a.model.openpi.action_chunk=100
        a.model.openpi.action_horizon=100""")
    s=s.replace("policy='one_step_all_valid_v1'","policy='multitask_100x14_global8_known4_v1',horizon=100")
    put(T/'train142.py',s)
    s=src('gar_worker117.py')
    s=span(s,'def targets(','def action_loss','from guide174 import targets\n\n')
    s=span(s,'            # Fresh optimizer','        model.sft_forward',"""            assert cfg.actor.gar_parent==cfg.actor.model.model_path
            assert model.config.action_chunk==model.config.action_horizon==100
            bridge116.install(model)
""")
    put(T/'gar_worker117.py',s.replace('np.zeros(5,','np.zeros(9,').replace('minlength=5','minlength=9'))
    s=src('train142_worker.py').replace('torch.arange(50','torch.arange(100')
    s=edit(s,'    return (errors[...,:14].masked_fill(~valid[...,None],0).sum((1,2))/(14*n)).mean()',"""    from guide174 import weighted
    return weighted(errors,valid,m)""")
    s=s.replace('if self.cfg.actor.global_batch_size==64:', 'if self.cfg.actor.global_batch_size==32:')
    s=s.replace('self.priority=meta.priority','self.priority=meta.catalog')
    put(T/'train142_worker.py',s)
    for name in ('gar_cache124.py','gar_prefix130.py'):
        put(T/name,src(name).replace('1018','1068').replace('968, 50','968, 100').replace('-1, 50, -1','-1, 100, -1'))
    put(T/'style_cache152.py',src('style_cache152.py').replace("_all=x['batch']==64","_all=True"))
    put(T/'train142_data.py',src('train142_data.py').replace('min(50,left)','min(100,left)'))
    put(T/'retry_data148.py',src('retry_data148.py').replace('torch.from_numpy(actions.copy())','torch.from_numpy(np.pad(actions,((0,50),(0,0)),mode="edge"))'))
    s=src('style_data152.py')
    s=span(s,'def hint_table','def edges','')
    s=span(s,'            out=np.full','                self.follow.extend',"""            if r['style']=='follow':
                begin,end=r['focus']
                begin=max(int(times[0]),r['goals'][0]-100)
                assert begin<=end<r['stop']
                self.route.setdefault(r['group'],[]).append((pos,n,begin-int(times[0]),end-begin+1))
""")
    s=span(s,'                    h=0','                    self.rec.append','')
    s=span(s,'                for k in range(4,0,-1):','                self.alt[r','')
    s=span(s,'            spans.extend','            pos+=n*mul','')
    s=span(s,'        self.priority=np.concatenate','    def index',"""        from guide174 import catalog
        self.catalog=catalog(self.rows,info,prev.EVENTS)
        self.priority=self.catalog[0]
        self.lengths=self.catalog[1][BASE:]
        self.keys=sorted(self.alt['fast'])
        assert pos==NEW+len(self.pairs)==len(self.priority)
""")
    s=s.replace('np.arange(1,51)','np.arange(1,101)').replace('c.model.action_horizon,c.model','100,c.model')
    s=s.replace('if self.width==64 else int(rng.integers(6608))','').replace('if self.width==64 else int(rng.integers(RAW))','')
    s=s.replace("    with patch.object(size_pools,'PoolWindows',f):return size_pools.build_loader(copy,world,rank)","""    create=dl.create_torch_dataset
    with patch.object(dl,'create_torch_dataset',lambda dc,h,model:create(dc,100,model)),patch.object(size_pools,'PoolWindows',f):
        return size_pools.build_loader(copy,world,rank)""")
    put(T/'style_data152.py',s)
    s=(M/'maps159.py').read_text().replace("G/'handoff159'","G/'handoff174'").replace('if width==64:', 'if width==32:')
    s=span(s,'                # A few','            if include:',"""                if max(times[0],r['goals'][0]-100)<=t<=end:include=True
""")
    put(M/'maps174.py',s)
    s=(M/'test170.py').read_text().replace('prepare170 import H','build174 import W').replace('gar170-one','gar174-one')
    s=s.replace("==read(G/'finished.json')['raw']","==c.actor.model.model_path").replace('sc._all=w==64','sc._all=True').replace('if w==64 else None','').replace('ids[ids>=ds.NEW] if w==32 else ids','ids')
    s=s.replace('assert len(y)==b','assert y.shape==(b,100,32) and len(y)==b')
    put(M/'test174.py',s)
    write(T/'active159.json',dict(part=0,map=str(W/'active/32-0/slots.npy')))
def test(kind):
    subprocess.run([PY,'-Bu',M/'test174.py',kind,'32','12'],cwd=B,env=dict(env(T),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),check=True)
if __name__=='__main__':
    make()
    import maps174
    test('focus')
    for i in range(3):
        d=maps174.plan(32,i,True)
        print(i,read(d/'map.json'),flush=True)
    with maps174.lease(W/'active/32-0',True):
        test('check')
        test('images')
    print('OK174',read(T/'read159.json'),flush=True)
