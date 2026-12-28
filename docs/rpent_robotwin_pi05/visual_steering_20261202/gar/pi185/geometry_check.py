"""How well can copying the current teacher feature do? CPU-only sanity test with measured targets."""
from pathlib import Path
import json, time, os
import torch
from torch.nn import functional as F
import numpy as np
from supervision import Space, spatial, joint

D=Path(__file__).resolve().parents[2]/'handoff182/pi185'

def analyze():
    torch.manual_seed(185)
    torch.set_num_threads(4)
    meta=json.loads((D/'teacher.json').read_bytes())
    assert [m['task'] for m in meta]==list(range(5))
    target=torch.stack([torch.from_numpy(np.load(D/f'feature-{i}.npy')) for i in range(5)])
    assert target.shape==(5,5,3,16,2048)
    a,b=target[:,:-1],target[:,1:]
    adj=F.cosine_similarity(a,b,dim=-1)
    copy=F.cosine_similarity(target[:,0],target[:,4],dim=-1)
    cos=F.cosine_similarity(target[:,0],target[:,0].flip(2),dim=-1)
    # A whole-task swap tests whether a large cosine is specific to a particular scene.
    swap=F.cosine_similarity(target[:,0],target[:,4].roll(1,0),dim=-1)
    # Relative BF16 quantization error of subtracting independently cached descriptors.
    error=(b.bfloat16().float()-a.bfloat16().float())-(b-a)
    ratio=(error.square().sum((0,1,3,4))/(b-a).square().sum((0,1,3,4)).clamp_min(1e-8)).sqrt()
    x=[torch.randn(5,160,64,requires_grad=True)for _ in range(18)]
    model=Space(64,width=64)
    valid=torch.ones(5,5,3,16,dtype=torch.bool)
    report=dict(teacher_frames=25,teacher_images=75,views=['head','left','right'],
              adjacent=adj.mean((0,1,3)).tolist(),copy160=copy.mean((0,2)).tolist(),
              reversed_cells=cos.mean((0,2)).tolist(),cross_task=swap.mean((0,2)).tolist(),
              delta_quant_relative=ratio.tolist(),readout_test={})
    for delta in (True,False):
        model.zero_grad(set_to_none=True)
        for v in x:v.grad=None
        output=model(x,torch.ones(5,160,dtype=torch.bool))
        loss=spatial(output,target,valid,delta=delta).mean()
        loss.backward()
        assert torch.isfinite(loss) and all(v.grad.isfinite().all()and v.grad.abs().sum()>0 for v in x)
        report['readout_test']['delta' if delta else 'absolute']=dict(
            mock_input=True,real_target=True,finite_layers=len(x),loss=loss.item())
    print(report,flush=True)
    (D/'targets.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    for _ in range(180):
        if (D/'teacher.json').is_file():break
        time.sleep(5)
    analyze()
