"""Derive a fresh training directory from the verified joint pilot, without a midterm."""
import os, sys, hashlib, json, subprocess, shutil
from pathlib import Path
from joint_deck185 import D as tested, W,J,B,PY,env,read,write,LABELS,M
from build182 import JOBS
import durable185

D=tested.with_name('main185-joint-64-12')
job=JOBS/'gar185-five'
P=W/'pi185'
def environment(devices='5,6'):
    return dict(env(D),CUDA_VISIBLE_DEVICES=devices,GAR185_LABELS=str(LABELS),
                GAR185_HOME=str(W),GAR185_LABELS_WARM='0',GAR185_LABELS_PARTIAL='0')
def check():
    assert __debug__ and not os.getenv('CUDA_VISIBLE_DEVICES') and not job.exists()
    assert read(P/'labels185.json')['keys']==617684 and read(P/'joint-probe.json')['step']==12
    assert read(P/'pair-warm.json')['tests'][1]['writes']==[0,0]
    record=read(J/'audit185.json')
    assert record['episodes']==2799 and record['physical_starts']==617684
    assert read(J/'draws64.json')['draw_sha256']==record['draw_sha256']
    assert read(J/'draws64.json')['steps']==125000
    D.mkdir(exist_ok=True)
    assert D.resolve()==D
    for name,digest in read(tested/'joint185-code.json').items():
        src=tested/name
        assert hashlib.sha256(src.read_bytes()).hexdigest()==digest
        code=src.read_text()
        if name=='train142.py':
            assert code.count(',100000]')==2 and 'armhalf182' not in code
            code=code.replace(',100000]',']')
        if name=='storage159.py':
            assert code.count(', 112500, 100000')==2
            code=code.replace(', 112500, 100000',', 112500')
        compile(code,name,'exec')
        (D/name).write_text(code)
    for name in ('label114.json','mix143.json','pool140d_labels.json','active159.json'):
        shutil.copyfile(tested/name,D/name)
    assert durable185.recover(job,'joint',D)==0
    subprocess.run([PY,'-Bu',Path(__file__),'cpu'],env=environment(''),cwd=B,check=True)
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in D.glob('*.py')}
    write(D/'production.json',dict(code=files,batch=64,updates=125000,draws=record['draw_sha256'],
        keep=list(durable185.KEEP),interim_eval=[],cache='segmented',save_every=500))
    print('PRODUCTION185_READY',len(files),flush=True)

def cpu():
    # Exercise actual pack/unpack, action weights remain separate from the head.
    import torch, tempfile, numpy as np
    sys.path.insert(0,str(D))
    import train142 as tr
    from style_data152 import Render,block
    import joint_worker185 as jw
    import gar_checkpoint125 as ck
    from unittest.mock import patch
    for mode,expected in [('fill',1368),('run',4000)]:
        path,cfg=tr.prepare(mode)
        assert cfg.runner.max_steps==expected and cfg.actor.global_batch_size==64
        assert list(cfg.actor.gar_keep)==[125000,112500]
        if mode=='run':assert cfg.runner.save_interval==500 and path==job
    edges=read(J/'draws64.json')['edges']
    assert len(edges)==31 and edges[0]==0 and edges[-1]==125000
    seq=np.load(J/'draws64.npy',mmap_mode='r')
    for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
        slots=np.load(J/'active'/f'64-{i}/slots.npy',mmap_mode='r')
        assert block(lo,64)==block(hi-1,64)==i and 0<hi-lo and hi%500==0
        assert (slots[seq[lo*64:hi*64]]>=0).all()
    with tempfile.TemporaryDirectory(dir=D)as folder:
        path=Path(folder)
        for rank in (0,1):
            key='gar185_space.readout.weight'
            head=torch.arange(1024)+rank
            state=dict(model={'main':torch.ones(2),key:head},optimizers={'t':rank+4},
                       lr_schedulers={'step':500},rng=torch.arange(8),fsdp_version=2)
            pol=dict(step=500,gar_format=ck.FORMAT)
            def fakepack(model,policy,verified):
                assert list(model)==['main']
                return {'frozen_sha256':'fixture'}
            with patch.object(ck,'pack',fakepack):
                jw.writer(ck.write_rank)(path,rank,state,pol)
            write(path/'size_policy.json',pol)
            saved=jw.reader(ck.load_rank)(path,rank,{'main':torch.ones(2)})
            assert torch.equal(saved['model'][key],head) and saved['optimizers']==state['optimizers']
            assert saved['lr_schedulers']==state['lr_schedulers'] and torch.equal(saved['rng'],state['rng'])
    print('checked both rank writers/readers with small tensors, all 30 map boundaries, no midterm',flush=True)

if __name__=='__main__':
    if sys.argv[1:] == ['check']:check()
    elif sys.argv[1:] == ['cpu']:cpu()
    else:raise ValueError('check or cpu')
