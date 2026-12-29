"""CPU FP32, identical current sampler, prompts and noise, separate 2500-step weights."""
import gc
import os
import sys
import time
from pathlib import Path
import recheck186 as check
from recheck186 import BASE, trainer

def run():
    import torch
    from xmodel import load
    from xdata import WEIGHTS, read, write
    from joint186 import Joint, restore, weights
    check_weight=weights(999)[0]
    os.nice(10)
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(185)
    proc, base = load(WEIGHTS)
    rows = check.inputs(torch,base,proc)
    del base.vlm,proc
    model = Joint(base,200).eval()
    out = BASE/('compare2500' if check_weight==1.5 else 'compare075')
    for label, root in [('old', BASE/'recipe0/run'),('current', BASE/'run')]:
        while True:
            info=read(root/'latest.json')
            if info['step']>=2500:
                break
            if not (Path('/proc')/str(read(BASE/'current.json')['worker'])).exists():
                raise RuntimeError('training owner unavailable')
            time.sleep(2)
        step=info['step']
        f=root/f'step-{step:06d}.pt'
        assert f.stat().st_size == info['step_bytes']
        state=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
        assert state['step']==step and state['version']==186 and state['window']==160
        restore(model,state)
        del state
        gc.collect()
        check.REPORT=out/label
        check.REPORT.mkdir(parents=True,exist_ok=True)
        print(label,step,flush=True)
        check.report(torch,model,rows,step)
        write(check.REPORT/'done.json',dict(step=step,relative_scale=check_weight,space_scale=.3,rate=.5))

if __name__=='__main__':
    if len(sys.argv)==1:
        cfg=trainer.runtime()
        cfg.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',
            X186_EXTERNAL_PIN='1',OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',
            X186_SEM_RATE='0.5',GAR185_LABELS=str(Path.home()/'gar183/omni185-fp16'))
        os.execve(trainer.PY,[str(trainer.PY),'-Bu',str(Path(__file__).resolve()),'inner'],cfg)
    assert sys.argv[1:]==['inner'] and os.environ['CUDA_VISIBLE_DEVICES']==''
    run()
