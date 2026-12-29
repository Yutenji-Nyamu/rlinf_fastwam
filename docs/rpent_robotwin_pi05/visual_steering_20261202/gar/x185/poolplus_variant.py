"""Keep both captures. Select the independently validated smooth drawer branch by stable key."""
from pathlib import Path
import os,time
from poolplus186 import BASE,DATA,read,save,sha
OLD_KEY='xrecover186-0-53'
KEY=OLD_KEY+'-smooth'
ALT=DATA/'alternative'
CONTROL='3d05f68a9ad16ceb3a28b64c13278e7e4e077d49492e1b58e12d6d00baa2049b'
BEFORE='12a86056920ed194298391b4eb278aa1aaf3e65ff7238e22ac311346feb5acd4'


def location(key):
    return ALT if key==KEY else DATA


def folder(r):
    key=r['key']
    assert key==f"xrecover186-{r['t']}-{r['seed']}" or (key==KEY and r['t']==0 and r['seed']==53)
    return location(key)/'frames'/key


def reference(key):
    return read(location(key)/'issued'/(key+'.json'))


def replace(items,*,camera):
    assert len(items)==124 and sum(len(r['starts']) for r in items)==22226
    idx,=[i for i,r in enumerate(items) if r['key']==OLD_KEY]
    before=items[idx]
    assert before['control']==BEFORE and before['cut']==206
    if camera:
        path=ALT/'frames'/KEY/'pass.json'
        while not path.is_file():time.sleep(3)
    else:
        path=ALT/'candidate'/(KEY+'.json')
    after=read(path)
    assert after['key']==KEY and after['control']==CONTROL
    assert (after['cut'],after['n'])==(30,264) and after['starts']==list(range(30,264))
    assert after['stable'] and after['success'] and after['style']=='recovery'
    assert all(before[k]==after[k] for k in ('t','seed','task','text','params'))
    rows=items.copy()
    rows[idx]=after
    assert len({r['key'] for r in rows})==124 and sum(len(r['starts']) for r in rows)==22402
    return rows


def encode_one():
    import fcntl,subprocess
    assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('5','6')
    path=ALT/'frames'/KEY/'pass.json'
    print('waiting for new 53',time.time(),flush=True)
    with (BASE/'plus-smooth.lock').open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not path.exists():time.sleep(3.)
        row=read(path)
        assert row['key']==KEY and row['control']==CONTROL and row['n']==264 and row['cut']==30
        gpu=os.environ['CUDA_VISIBLE_DEVICES']
        while True:
            free=int(subprocess.check_output(['nvidia-smi','--id='+gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits']))
            if free>=10240:break
            time.sleep(3.)
        import poolplus_stream as stream
        import torch
        assert torch.cuda.device_count()==1
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(5.8*2**30/torch.cuda.get_device_properties(0).total_memory,0)
        start=time.monotonic()
        with torch.inference_mode():
            model=stream.teacher.teacher().cuda()
            stream.one(model,row,'encode')
        out=stream.LOCAL/(KEY+'.safetensors')
        with stream.safe_open(str(out),framework='pt',device='cpu') as z:
            v=z.get_tensor('feature')
            assert tuple(v.shape)==(234,3,16,2048) and torch.isfinite(v).all()
            assert z.get_tensor('frame').tolist()==list(range(30,264))
            ident=z.metadata()
            assert ident==stream.inputs(row)[-1]
        receipts=dict(key=KEY,sha256=sha(out),meta=ident,shape=list(v.shape),gpu=int(gpu),
                      seconds=round(time.monotonic()-start,2),peak_gib=torch.cuda.max_memory_reserved()/2**30)
        save(BASE/'poolplus_smooth_teacher.json',receipts)
        print('done',receipts,flush=True)


if __name__=='__main__':
    encode_one()
