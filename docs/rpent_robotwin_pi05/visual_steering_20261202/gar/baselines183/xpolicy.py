"""In-process equivalent of upstream X-VLA's RoboTwin client and /act endpoint.

The two scipy calls intentionally match the author's RT2 representation,
including its quaternion slot order. No cabinet state or oracle is an input.
"""
from pathlib import Path
import argparse, sys, time, os, json
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

def encode(ee):
    x=np.asarray(ee,float).reshape(2,8)
    mat=Rotation.from_quat(x[:,3:7]).as_matrix()
    return np.column_stack((x[:,:3],mat[:,:,:2].reshape(2,6),1-2*x[:,7])).ravel()

def decode(raw):
    p=np.asarray(raw,float).reshape(-1,10)
    u,v=p[:,3:9:2],p[:,4:9:2]
    e0=u/np.linalg.norm(u,axis=-1,keepdims=True)
    n=v-((e0*v).sum(1,keepdims=True)*e0)
    e1=n/np.linalg.norm(n,axis=-1,keepdims=True)
    q=Rotation.from_matrix(np.stack((e0,e1,np.cross(e0,e1)),axis=-1)).as_quat()
    # RoboTwin clips the -1 (close) and +1 (open) targets in set_gripper.
    return np.column_stack((p[:,:3],q,1-2*(p[:,9]>.7))).reshape(-1,16)

def check_client(path):
    import ast
    source=ast.parse((path/'evaluation/robotwin-2.0/client.py').read_text())
    names=('quat_to_rotate6D','rotate6D_to_quat')
    selected=[f for f in source.body if isinstance(f,ast.FunctionDef) and f.name in names]
    assert len(selected)==2
    env=dict(R=Rotation,np=np)
    exec(compile(ast.Module(body=selected,type_ignores=[]),'client.py','exec'),env)
    rng=np.random.default_rng(183)
    x=rng.standard_normal((30,20)); y=rng.standard_normal(16)
    q=decode(x)
    for j in [0,1]:
        assert np.allclose(q[:,8*j+3:8*j+7],env[names[1]](x[:,10*j+3:10*j+9]),atol=1e-12)
        assert np.array_equal(encode(y)[10*j+3:10*j+9],env[names[0]](y[8*j+3:8*j+7]))
        assert (q[:,8*j+7]==1-2*(x[:,10*j+9]>.7)).all()
    print('RT2 conversion matches upstream on both arms')

class X:
    def __init__(self,path,device):
        import torch
        from models.modeling_xvla import XVLA
        from models.processing_xvla import XVLAProcessor
        self.device=device
        self.proc=XVLAProcessor.from_pretrained(path)
        self.model=XVLA.from_pretrained(path,torch_dtype=torch.float32).eval().to(device)
        self.torch=torch

    def act(self,rgb,ee,text,seed):
        t=self.torch
        t.manual_seed(seed)
        with t.inference_mode():
            inputs=self.proc([Image.fromarray(image) for image in rgb],text)
            inputs={k:v.to(self.device)for k,v in inputs.items()}
            inputs.update(proprio=t.tensor(encode(ee)[None],dtype=t.float32,device=self.device),
                          domain_id=t.tensor([6],dtype=t.long,device=self.device))
            x=self.model.generate_actions(**inputs,steps=10)[0].cpu().numpy()
            assert x.shape==(30,20) and np.isfinite(x).all()
            return x,decode(x)
def serve(args):
    start=time.monotonic()
    check_client(args.source)
    policy=X(args.weights,args.device)
    print('loaded',args.device,time.monotonic()-start)
    for row in sys.stdin:
        data=json.loads(row)
        t=time.monotonic()
        with np.load(data['input'],allow_pickle=False) as obs:
            x,u=policy.act(obs['rgb'],obs['ee'],data['text'],data['noise'])
        assert np.isfinite(u).all()
        np.savez(data['output'],raw=x,action=u,seconds=time.monotonic()-t)
        print('OK183',data['output'],time.monotonic()-t,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--weights',type=Path,required=True)
    a.add_argument('--device',default='cpu')
    serve(a.parse_args())
