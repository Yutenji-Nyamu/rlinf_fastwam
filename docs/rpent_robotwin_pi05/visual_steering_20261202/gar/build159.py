"""Build the production 100k recipe from the accepted 152 trainer and the staged 158 width patches."""
from switch155 import M,G,B,read,write
from pathlib import Path
import os,sys,subprocess,shutil,json,hashlib
W=G/'handoff159'
def directory(w,l):return G/f'train159-{w}-{l}'
def edit(path,old,new,n=1):
    src=path.read_text()
    assert src.count(old)==n,(path.name,old,src.count(old))
    src=src.replace(old,new)
    compile(src,path.name,'exec')
    write(path,src)
def build(w,l):
    assert (w,l)in ((32,12),(64,12),(64,6))
    h=directory(w,l)
    h.mkdir(exist_ok=True)
    for f in (G/'train152').iterdir():
        if f.suffix=='.py' or f.name in ('mix143.json','label114.json','pool140d_labels.json'):
            shutil.copy2(f,h/f.name)
    for mod in ['gar_worker117','gar_cache124','gar_prefix130','train142_data']:
        shutil.copy2(G/f'probe158-{w}-{l}'/(mod+'.py'),h/(mod+'.py'))
    for a,b in [('style_data159','style_data152'),('style_cache159','style_cache152'),('mem159','mem159')]:
        shutil.copy2(M/(a+'.py'),h/(b+'.py'))
    f=h/'train142.py'
    edit(f,"JOB='gar152-one'","JOB='gar159-one'")
    edit(f,"a.gar_parent=str(jobs/'gar143-one/checkpoints/global_step_48000')",f"""a.gar_parent=str(raw)
    a.global_batch_size={w}
    a.micro_batch_size={w//2}
    a.size_retained_layers=list(a.size_retained_layers[:{l}])
    a.gar_keep=[100000,90000]""")
    src=f.read_text()
    start=src.index("    if mode=='fill':")
    end=src.index("    return root/name,cfg",start)
    edit(f,src[start:end],"""    from style_data152 import edges,block
    schedule=edges(int(a.global_batch_size))
    # A cache boundary never sets the duration of the optimizer schedule.
    # Preserve a previously recorded recipe on resume, including the 30k baseline.
    recipe_file=root/name/'recipe.json'
    a.optim.total_training_steps=(int(READ(recipe_file)['optimizer']['total_training_steps'])
        if recipe_file.is_file() else int(schedule[-1]))
    loc=HERE.parent/'handoff159'
    active=READ(HERE/'active159.json')
    part=active['part']
    with open_dict(cfg.actor):
        cfg.actor.map159=active['map']
        cfg.actor.fill159=mode=='fill'
    if mode=='fill':
        import numpy as np
        cfg.runner.max_steps=math.ceil(len(np.load(Path(active['map']).parent/'order.npy'))/a.global_batch_size)
        cfg.runner.save_interval=-1
    elif not probe:
        cfg.runner.max_steps=schedule[part+1]
        prev=READ(root/name/'retention118.json')['latest'] if (root/name/'retention118.json').is_file() else 0
        if mode=='run':
            assert block(prev,int(a.global_batch_size))==part
            assert Path(active['map']).parent.parent.name=='active'
            if prev:
                ck=root/name/'checkpoints'/f'global_step_{prev}'
                assert READ(ck/'size_complete.json')['step']==prev and prev%500==0
                cfg.runner.resume_dir=str(ck)
""")
    edit(f,'VisualSteeringSftOne152',f'VisualSteeringSft159_{w}_{l}')
    edit(f,'batch=32,micro=16',f'batch={w},micro={w//2},layers={l}')
    edit(f,'==sum(r[\'hist\'])==192',f"==sum(r['hist'])=={w*6}")
    edit(f,'recipe=dict(name=job.name,steps=cfg.runner.max_steps','recipe=dict(name=job.name,steps=cfg.runner.max_steps if mode!="run" else 100000')
    edit(f,"[50000,'lowest_distinct_500',45000]","[100000,'lowest_distinct_500',90000]")
    edit(f,"['latest']==50000","['latest']==cfg.runner.max_steps")
    x=h/'train142_worker.py'
    src=x.read_text()
    start=src.index('        original=ckpt.load_weights')
    end=src.index('        assert self.job117.name',start)
    edit(x,src[start:end],"""        if self.cfg.actor.global_batch_size==64:
            from mem159 import cold_provider
            with patch('size_shared_vision.open_for_training',cold_provider):
                model=super().model_provider_func()
        else:
            model=super().model_provider_func()
        assert not torch.count_nonzero(model.gar_mask_proj.weight)
""")
    edit(x,"gar152-one","gar159-one",2)
    edit(x,'import gar_storage118 as storage','import storage159 as storage')
    edit(x,"            dest=self.job117", """            assert not stats['cache']['error'] and stats['cache']['conflicts']==0
            dest=self.job117""")
    # On formal restarts the data continue by global position. No extra weight updates for population.
    r=h/'storage159.py'
    shutil.copy2(B/'training/gar_storage118.py',r)
    edit(r,'(50000, 45000)), 30000)','(100000, 90000)), 500)')
    edit(r,'selected = [50000, other, 45000]','selected = [100000, other, 90000]')
    for file in h.glob('*.py'):compile(file.read_text(),file.name,'exec')
    return h
def trial(h,args,timeout=400):
    from run152 import PY,env
    subprocess.run([PY,'-Bu',M/'test159.py',*map(str,args)],cwd=B,env=dict(env(h),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),check=True,timeout=timeout)
def stage():
    W.mkdir(exist_ok=True)
    assert not (W/'running.json').exists()
    import maps159,recovery159
    recovery159.plan();recovery159.compile_capture()
    for w,l in ((32,12),(64,12),(64,6)):
        h=build(w,l)
        write(h/'active159.json',dict(part=0,map=str(W/'planning'/f'{w}-0/slots.npy')))
    trial(directory(32,12),['focus',32,12])
    maps159.allmaps(False)
    receipts=[]
    for w,l in ((32,12),(64,12),(64,6)):
        h=directory(w,l)
        with maps159.lease(W/'planning'/f'{w}-0',True):
            trial(h,['test',w,l])
        receipts.append(read(h/'tested159.json'))
    write(M/'tested159.json',receipts)
    print('recipes verified',receipts,flush=True)
if __name__=='__main__':stage()
