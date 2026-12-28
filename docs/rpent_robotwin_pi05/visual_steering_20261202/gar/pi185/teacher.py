"""Read 5 time-aligned camera triplets from each task. Never condition on another time."""
from pathlib import Path
import os,sys,time,hashlib,json
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

M=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(M/'baseline183/src/teach185'),str(M/'x185'),str(M/'five182')]
from omnivggt.models.omnivggt import OmniVGGT
from xdata import H,Frames,read
D=H/'pi185';X=H/'x185'
WEIGHT=Path.home()/'gar183/models/omni185/OmniVGGT.safetensors'
DIGEST='c9c3772b9bbfc648fa95ebffb3d9ff856f21e9b9712685eb0f98add53897969d'

def cameras(row,frames):
    # RT2: OpenCV world-to-camera transforms. Leave unknown extrinsics absent.
    root=Path(row['folder'])
    if row['source']=='official':
        with np.load(root/'cameras.npz') as z:
            def a(k):
                return np.stack([z[cam+'_camera_'+k+'_cv'][frames]for cam in ('head','left','right')],axis=1)
            return a('intrinsic'),a('extrinsic')
    with np.load(root/'execution.npz')as z:
        if not {'extrinsic','intrinsic'}<=set(z.files):return None,None
        return np.repeat(z['intrinsic'][None],len(frames),axis=0),z['extrinsic'][frames]

def data():
    source=Frames()
    ids=np.load(D/'physical.npy')
    table=source.lookup[ids]
    rows=read(H/'joint/dense158/manifest159.json')
    for task in range(5):
        j,r=next((j,r)for j,r in enumerate(rows)if r['t']==task and len(r['starts'])>160 and r['style']==('normal' if task else 'follow'))
        ep=108+j
        chosen=ids[np.flatnonzero(table[:,0]==ep)[np.arange(5)*40]]
        seq=source.lookup[chosen,1]
        assert Path(source.sources[ep][1])==Path(r['folder'])
        assert (np.diff(seq)==40).all()
        k,e=cameras(r,seq)
        rgb=np.stack([source[ix][0] for ix in chosen])
        assert rgb.shape==(5,3,224,224,3)
        if k is not None:
            assert e.shape==(5,3,3,4) and k.shape==(5,3,3,3)
            k=k.astype(np.float32)
            k[...,0,:]*=224/320
            k[...,1,:]*=224/240
        yield task,r['seed'],rgb,k,e

def teacher():
    with WEIGHT.open('rb')as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**24),b''):h.update(b)
    assert h.hexdigest()==DIGEST
    # The full checkpoint already includes the image encoder. Never fetch a
    # second backbone via torch.hub during an offline teacher run.
    from unittest.mock import patch
    from types import SimpleNamespace
    state=load_file(str(WEIGHT))
    prefix='aggregator.patch_embed.'
    dino={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
    assert len(dino)>100
    def local(repo,name):
        assert (repo,name)==('facebookresearch/dinov2','dinov2_vitl14_reg')
        return SimpleNamespace(state_dict=lambda:dino)
    with patch.object(torch.hub,'load',local):
        net=OmniVGGT()
    net.load_state_dict(state,strict=True)
    return net.aggregator.eval().requires_grad_(False)

@torch.no_grad()
def encode(agg,x,k,e):
    x=torch.from_numpy(x).permute(0,1,4,2,3).contiguous().float().div_(255.)
    empty=torch.zeros(1,3,224,224)
    extr=None if e is None else torch.tensor(e,dtype=torch.float32)
    intr=None if k is None else torch.tensor(k,dtype=torch.float32)
    layers,start=agg.inference(x,extr,intr,empty,empty,[],[] if e is None else [0,1,2])
    z=layers[-1][:,:,start:,:].float().reshape(3,16,16,2048)
    z=F.avg_pool2d(z.permute(0,3,1,2),4).flatten(2).transpose(1,2)
    assert z.shape==(3,16,2048) and z.isfinite().all()
    return z

def run():
    torch.set_num_threads(8)
    examples=list(data())
    print('inputs',[(t,s,k is not None)for t,s,_,k,_ in examples],flush=True)
    if 'inspect' in sys.argv:return
    while not WEIGHT.is_file():time.sleep(20)
    model=teacher()
    summary=[]
    for t,seed,rgb,k,e in examples:
        t0=time.monotonic()
        y=torch.stack([encode(model,rgb[j:j+1],None if k is None else k[j:j+1],None if e is None else e[j:j+1])for j in range(5)])
        row=dict(task=t,seed=seed,calibrated=k is not None,seconds=time.monotonic()-t0,
                 rms=y.square().mean().sqrt().item(),delta=(y[1:]-y[:-1]).square().mean((1,2,3)).sqrt().tolist(),
                 distance=(1-F.cosine_similarity(y[1:],y[:-1],dim=-1)).mean((0,2)).tolist())
        print(row,flush=True)
        summary.append(row)
        np.save(D/f'feature-{t}.npy',y.numpy())
    (D/'teacher.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':run()
