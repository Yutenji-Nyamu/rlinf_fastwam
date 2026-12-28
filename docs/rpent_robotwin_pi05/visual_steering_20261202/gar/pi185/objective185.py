"""Action path unchanged. The spatial head sees only the suffix outputs of the current forward."""
import torch
from torch import nn
from fk185 import TCP, clean_joints, cooperation_mask
from supervision import Space, joint, spatial

class Auxiliary(nn.Module):
    def __init__(self,kinematics,inverse,channels,width=256):
        super().__init__()
        self.register_buffer('scale',inverse[0].detach().clone())
        self.register_buffer('offset',inverse[1].detach().clone())
        self.tcp=TCP(kinematics)
        self.space=Space(channels,width)

    def forward(self,*,action,noise,velocity,commands,real,layers,spans,start,features,visible,step):
        # GAR185 is the t=1 one-step flow. noise has the same masked entries used in the main pass.
        if len(layers)!=18:raise ValueError('expected 18 suffix states')
        if action.ndim:raise ValueError('supply the scalar returned by guide182.weighted')
        pred=clean_joints(noise,velocity,1.,self.scale,self.offset)
        truth=commands.detach()[...,:14].float()*self.scale+self.offset
        coop=cooperation_mask(start,spans,real)
        absolute,relative=self.tcp.loss(pred,truth,real,coop)
        slots=self.space([s[:,-160:]for s in layers],real)
        vision=spatial(slots,features,visible,delta=True)
        side=joint(torch.zeros_like(absolute),absolute,relative,vision,step)
        return action+side, dict(action=action.detach(),absolute=absolute.detach().mean(),
            relative=relative.detach().mean(),vision=vision.detach().mean(),weighted_aux=side.detach())

def check():
    """CPU gradient-flow test with real labels and simulated latent vectors, never a policy score."""
    from pathlib import Path
    import numpy as np,json,sys
    from inverse185 import inverse,DECK,ROOT
    sys.path.insert(0,str(DECK))
    from train142 import prepare
    from guide182 import weighted
    from fk185 import collaboration
    _,cfg=prepare('check')
    torch.manual_seed(185)
    torch.set_num_threads(3)
    norm=inverse(cfg)
    model=Auxiliary(ROOT/'x185/kinematics.npz',norm,32,width=32)
    rows=json.loads((ROOT/'joint/dense158/manifest159.json').read_bytes())
    selected=[next(r for r in rows if r['t']==i and len(r['starts'])>160 and
            r['style']==('normal' if i else 'follow'))for i in range(5)]
    starts=torch.tensor([r['starts'][0]for r in selected])
    spans=torch.tensor([collaboration(r)for r in selected])
    target=torch.tensor(np.stack([np.load(Path(r['folder'])/'q.npy',mmap_mode='r')[
            int(k)+1:int(k)+161]for k,r in zip(starts,selected)]),dtype=torch.float32)
    features=torch.stack([torch.tensor(np.load(ROOT/f'pi185/feature-{i}.npy'))for i in range(5)])
    visible=torch.ones(5,5,3,16,dtype=torch.bool)
    real=torch.ones(5,160,dtype=torch.bool)
    known=torch.zeros_like(target,dtype=torch.bool)
    known[:,33,:6]=True
    y=(target-norm[1])/norm[0]
    noise=torch.where(known,y,torch.randn_like(y))
    suffix=[torch.randn(5,160,32,requires_grad=True)for _ in range(18)]
    velocity=(noise-y+torch.randn_like(y)*.05).requires_grad_()
    def run(step):
        action=weighted((velocity-(noise-y)).square(),real,known)
        return model(action=action,noise=noise,velocity=velocity,commands=y,real=real,layers=suffix,
            spans=spans,start=starts,features=features,visible=visible,step=step)
    zero,z=run(0)
    torch.testing.assert_close(zero,z['action'],atol=0.,rtol=0.)
    total,stats=run(2000)
    total.backward()
    assert torch.isfinite(total)and velocity.grad.isfinite().all()
    assert all(v.grad.isfinite().all()and v.grad.abs().sum()>0 for v in suffix)
    assert all(a.grad.isfinite().all()for a in model.parameters())
    assert not features.requires_grad
    r=dict(simulated_suffix=True,simulated_velocity=True,real_states=5*160,real_camera_triplets=25,
           readout_layers=len(suffix),zero_step_exact=True,finite=True)
    print(r,flush=True)
    (ROOT/'pi185/objective-test.json').write_text(json.dumps(r))

if __name__=='__main__':
    import sys,os,subprocess
    from pathlib import Path
    here=Path(__file__).resolve().parent
    if '--cpu' in sys.argv:
        assert not torch.cuda.is_available()
        check()
    else:
        sys.path.insert(0,str(here.parent/'five182'))
        from build182 import env,B,PY
        subprocess.run([PY,'-Bu',__file__,'--cpu'],env=dict(env(here.parents[1]/'pilot185-64-12'),
          CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='3'),cwd=B,check=True)
