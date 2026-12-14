"""Matched inference on UV variants, plus GPU timing of first-frame deghosting."""
import sys, os, time, json, subprocess
from pathlib import Path
import numpy as np
import sim_trial_queue as s

def gpu(root):
    import torch
    import torch.nn.functional as F
    sample=np.load(root/"round59/DE/spatial/worker/spatial-lod.npz")
    fixed=torch.as_tensor(sample["head_native"][0],device="cuda",dtype=torch.float32)
    mix=torch.as_tensor(sample["head_mixed"],device="cuda",dtype=torch.float32)
    orig=mix[:1]
    gauss=torch.arange(-12,13,device="cuda").float()
    gauss=torch.exp(-.5*(gauss/3).square())
    gauss=(gauss/gauss.sum())[None,None,None]
    def filt(x):
        changed=((x-orig).abs().amax(-1)>4).float()[:,None]
        a=F.max_pool2d(changed,(1,21),1,(0,10))
        a=F.max_pool2d(a,(21,1),1,(10,0))
        a=F.conv2d(F.pad(a,(12,12,0,0),mode='reflect'),gauss)
        a=F.conv2d(F.pad(a,(0,0,12,12),mode='reflect'),gauss.transpose(2,3))
        return torch.lerp(fixed,x,a.permute(0,2,3,1)).round().clamp(0,255).byte()
    x=mix[1:]
    for _ in range(12):filt(x)
    vals=[]
    for _ in range(11):
        torch.cuda.synchronize()
        t=time.perf_counter()
        for _ in range(25):filt(x)
        torch.cuda.synchronize()
        vals.append((time.perf_counter()-t)*40)
    ref=np.load(root/"deghost/DE/spatial/worker/spatial-lod.npz")["head_feather"]
    actual=filt(mix).cpu().numpy()
    diff=abs(actual[1:].astype("f")-ref[1:])
    log=dict(batch4_ms=float(np.median(vals)),times_ms=vals,vs_cpu_mae=float(diff.mean()),vs_cpu_max=float(diff.max()))
    (root/"uv59/feather-gpu.json").write_text(json.dumps(log))
    print(log)
    np.save(root/"uv59/head_gpu.npy",actual)

def main(root):
    path=root/"uv59/DE/spatial/worker"
    sys.path.append(str(Path.home()/"deployment-20261130/dojo-kit-reuse56"))
    queue=s.read(s.B/"size-ranking-1207/queue.json")
    assert queue["stage"]=="simulator_replay" and Path(queue["directory"])==root
    assert (root/"width/DE/ref.json").exists()
    assert not (root/"width/DG/repeat.json").exists()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=s.read(s.FORMAL/"native-g5.json")["device_view"]["uuid"])
    subprocess.run([sys.executable,"-B",__file__,"time",root],env=env,check=True,timeout=65)
    with np.load(path/"spatial-lod.npz") as z:
        imgs=dict(z)
    for tag in ("uv","tint","detail"):
        for side in ("head","left","right"):
            imgs[side+"_left"+tag]=imgs[side+"_"+(tag if side=="left" else "feather")]
    for side in ("head","left","right"):
        imgs[side+"_gpu"]=np.load(root/"uv59/head_gpu.npy") if side=="head" else imgs[side+"_feather"]
    np.savez(path/"spatial-lod.npz",**imgs)
    s.dojo_policy(5,root/"uv59/DE","refine")

if __name__=='__main__':
    (gpu if sys.argv[1]=="time" else main)(Path(sys.argv[2]))
