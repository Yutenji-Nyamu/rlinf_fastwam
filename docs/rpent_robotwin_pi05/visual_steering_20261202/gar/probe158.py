"""Build disposable, identical-input B32 and B64 probes with real GAR data and shared BF16 caches."""
from switch155 import G,M,B,read,write
from pathlib import Path
import os,sys,subprocess,shutil,hashlib,json,numpy as np
D=M/'dense158'
def directory(width,layers):
    assert (width,layers)in ((32,12),(64,12),(64,6))
    return G/f'probe158-{width}-{layers}'
def build(width,layers):
    p=directory(width,layers)
    p.mkdir(exist_ok=True)
    for f in (G/'train152').iterdir():
        if f.suffix=='.py' or f.name in ('mix143.json','label114.json','pool140d_labels.json'):
            shutil.copy2(f,p/f.name)
    for name in ('gar_cache124','gar_worker117','gar_shared130','gar_prefix130'):
        shutil.copy2(B/'training'/(name+'.py'),p/(name+'.py'))
    shutil.copy2(M/'style_data158.py',p/'style_data152.py')
    def edit(module,old,new):
        f=p/(module+'.py')
        raw=f.read_text()
        assert raw.count(old)==1,(module,old,raw.count(old))
        src=raw.replace(old,new)
        compile(src,f.name,'exec')
        write(f,src)
    b=width//2
    # Use the same 128 physical source rows across all trials. No cross-width cache sharing.
    edit('train142',"a.gar_parent=str(jobs/'gar143-one/checkpoints/global_step_48000')",f"""a.gar_parent=str(raw)
    assert mode=='probe'
    a.global_batch_size={width}
    a.micro_batch_size={b}
    if {layers}==6:
        a.size_retained_layers=list(a.size_retained_layers[:6])
    assert len(a.size_retained_layers)=={layers}""")
    edit('train142',"assert mode in ('check','probe','fill','run') and __debug__","assert mode=='probe' and __debug__")
    edit('train142',"==sum(r['hist'])==192",f"==sum(r['hist'])=={b*12}")
    edit('train142',"VisualSteeringSftOne152",f"VisualSteeringProbe158_{width}_{layers}")
    edit('train142','batch=32,micro=16',f'batch={width},micro={b}')
    edit('train142_data','global_batch==32',f'global_batch in (32,{width})')
    edit('style_data152','        self.style=style_source;self.probe=probe',f"""        self.style=style_source;self.probe=probe
        if probe:
            self.start=0
            self.count=12*{width}""")
    edit('style_data152','    def __getitem__(self,ix):',"""    def __getitem__(self,ix):
        sample=self._source_item(ix)
        if self.probe:sample['size_visual_frame']=np.int64(ix%128)
        return sample
    def _source_item(self,ix):""")
    f=p/'train142_worker.py'
    s=f.read_text()
    a=s.index('        original=ckpt.load_weights')
    z=s.index("        assert self.job117.name",a)
    s=s[:a]+"""        # Start from the unconditioned official single-task expert. The new marker starts at zero.
        from size_shared_vision import SharedFrames,visual_identity
        def bank(cfg,tower):
            assert self.cfg.actor.micro_batch_size=="""+str(b)+"""
            tag=dict(frames=128,version=158,width=cfg.actor.global_batch_size,visual=visual_identity(tower),
                     seed=cfg.actor.seed,manifest=cfg.actor.dataset152)
            return SharedFrames(Path(cfg.runner.logger.log_path)/'vision158',tag)
        with patch('size_shared_vision.open_for_training',bank):
            model=super().model_provider_func()
        assert not torch.count_nonzero(model.gar_mask_proj.weight)
""" +s[z:]
    write(f,s)
    edit('train142_worker','        self.priority=meta.priority\n        self.channels152=channel_index(meta)',"""        ids=np.array([meta.index(i)for i in range(128)])
        self.priority=meta.priority[ids]
        self.channels152=channel_index(meta)[ids]""")
    edit('train142_worker','            open_mixed(self)',"""            from gar_prefix130 import LazyPrefix
            self._prefix125=LazyPrefix(self,'cache_full')
            assert self._prefix125.shared and self._prefix125.stage.shape[0]==self.micro_batch_size""")
    edit('gar_shared130','images.total != 13460','images.total != 128')
    edit('gar_shared130','micro=16, queries=1018','micro='+str(b)+', queries=1018, manifest158=cfg.actor.dataset152')
    edit('gar_shared130','Path("/dev/shm") / f"gar-kv130-{os.getuid()}"','Path(worker.cfg.runner.logger.log_path)/"kv158"')
    edit('gar_worker117','self.micro_batch_size == 16',f'self.micro_batch_size == {b}')
    edit('gar_cache124','worker.micro_batch_size == 16',f'worker.micro_batch_size == {b}')
    for module in ['gar_cache124','gar_prefix130']:
        edit(module,'(16, 1, 1018, 256)',f'({b}, 1, 1018, 256)')
        edit(module,'size // 16',f'size // {b}')
    edit('gar_cache124','(16, 18, 2, 1, 968, 256)',f'({b}, 18, 2, 1, 968, 256)')
    for shape in ('*SHAPE','*states.shape[1:]'):
        edit('gar_prefix130',f'((16, {shape})',f'(({b}, {shape})')
    for f in p.glob('*.py'):compile(f.read_text(),f.name,'exec')
    return p

def verify(width,layers,has_rgb):
    p=directory(width,layers)
    sys.path.insert(0,str(p))
    import train142 as tr,style_data152 as ds,train142_worker as worker,gar_shared130
    import torch
    torch.set_num_threads(1)
    j,cfg=tr.prepare('probe')
    assert j.name=='probe152' and cfg.runner.max_steps==12 and cfg.runner.resume_dir is None
    assert cfg.actor.gar_parent==read(G/'finished.json')['raw'] and cfg.actor.speed152=='original'
    assert cfg.actor.micro_batch_size==width//2 and cfg.actor.global_batch_size==width
    assert len(cfg.actor.size_retained_layers)==layers and cfg.runner.save_interval==-1
    bank=ds.metadata(cfg)
    ids=np.asarray([bank.index(i)for i in range(128)],dtype='<i8')
    assert np.array_equal(ids,[bank.index(128+i)for i in range(128)])
    bins=np.bincount(ds.channel_index(bank)[ids],minlength=11)
    assert bins[10] and bins[8:10].sum() and bins[2:8].sum()
    digest=hashlib.sha256(ids.tobytes())
    if has_rgb:
        if sys.argv[1]=='sparse':
            # Only test transport on real archived rows, never synthesize missing frames.
            samples=[i for i in ids if i<ds.NEW]
            old={r['key']:r for r in read(M/'frames155/manifest.json')if r['style'] in ds.STYLES}
            real={};positions={}
            for key,(j,i,hidden)in enumerate(bank.pairs,ds.NEW):
                r=bank.info[j]
                if r['style']=='recovery':continue
                t=r['starts'][i]
                if r['style']=='follow':
                    if t!=r['anchor']:continue
                    with np.load(M/'follow-bank154'/(r['group']+'.npz'))as z: frame=z['rgb']
                else:
                    valid=old[r['key']]['starts']
                    if t!=valid[3] or hidden:continue
                    frame=np.load(M/'frames155'/(r['key']+'-rgb.npy'),mmap_mode='r')[3].copy()
                real[j]=({t:frame},np.load(D/'state'/(r['key']+'.npy')))
                positions[key]=j
                if len(real)>=160:break
            selected=list(positions)
            take=len(ids)-len(samples)
            samples.extend(selected[i]for i in np.linspace(0,len(selected)-1,take,dtype=int))
            assert len(samples)==128
            ds.Render.index=lambda d,i:int(samples[i%128])
            get=ds.Sources.__getitem__
            def available(d,k):
                if k>=ds.RAW:
                    j=d.map[k-ds.RAW][0]
                    if j in real:d.arr[j]=real[j]
                return get(d,k)
            ds.Sources.__getitem__=available
            cfg.data.num_workers=0
        else:assert (D/'capture.json').is_file()
        for rank in (0,1):
            source,_=ds.loader(cfg,2,rank)
            it=iter(source)
            for i in range(128//width):
                obs,y,n,k=next(it)
                assert len(y)==width//2
                assert np.array_equal(np.asarray(k),np.arange(i*width+rank,(i+1)*width,2))
                assert np.isfinite(np.asarray(y)).all() and np.min(np.asarray(n))>0
            del it
    result=dict(batch=width,layers=layers,images=has_rgb,shared=True,seed=int(cfg.actor.seed),inputs=digest.hexdigest(),hist=bins.tolist(),micro=width//2,steps=12)
    if sys.argv[1]=='sparse':
        result['inputs']=hashlib.sha256(np.array(samples,dtype='<i8').tobytes()).hexdigest()
        result['hist']=np.bincount(ds.channel_index(bank)[samples],minlength=11).tolist()
    write(p/('sparse.json' if sys.argv[1]=='sparse' else 'images.json' if has_rgb else 'cpu.json'),result)
    print(result,flush=True)
def stage():
    from run152 import PY,env
    out=[]
    for w,l in ((32,12),(64,12),(64,6)):
        p=build(w,l)
        subprocess.run([PY,'-Bu',__file__,'verify',str(w),str(l)],cwd=B,env=dict(env(p),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),check=True)
        out.append(read(p/'cpu.json'))
    assert len({x['inputs']for x in out})==1
    write(M/'probe158.json',out)
if __name__=='__main__':
    if sys.argv[1] in ('verify','images','sparse'):verify(int(sys.argv[2]),int(sys.argv[3]),sys.argv[1]!='verify')
    else:stage()
