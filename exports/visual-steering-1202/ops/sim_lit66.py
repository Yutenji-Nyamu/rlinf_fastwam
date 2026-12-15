"""Reproject rendered surface pixels to the three depth-calibrated reset cameras.
Run inside the separate SpatialRT benchmark. Never fetch a later native foreground.
"""
import sys
from pathlib import Path
import numpy as np

def apply(cal,reg,side,idx,bg,plate,repeats,view,mats,f,poses,cams,indices,live,truth,real,outputs,stats,metrics,benchmark,only_warp=False):
    import torch
    from spatialrt.ops.splitspace import GBufferSplitSpaceSensor
    n,h,w=bg.shape[:3]
    gpu=lambda v:torch.as_tensor(v,device='cuda',dtype=torch.float32)
    depth=np.asarray([p[f'z{idx}'] for p in plate])
    depth=np.where((depth>.01)&np.isfinite(depth),depth*100.,1e4).astype('f')
    ids=GBufferSplitSpaceSensor(reg,np.zeros_like(bg),depth,n,fov_deg=np.degrees(2*np.arctan(w/(2*f))),exposure_scale=1.)
    mesh=ids.v_col.detach().clone()
    ids.v_col[:,0]=(ids.v_link.float()+1)/255.
    ids.v_col[:,3]=-1.
    label=ids.render(poses,cams,indices,False)[...,0].clone().long()
    rendered=live.render(poses,cams,indices,True)
    rendered=rendered.clone()
    dst=(rendered[...,:3]*255.+.5).clamp(0,255).byte()
    dst=torch.where((label>0)[...,None],dst,torch.as_tensor(bg,device='cuda'))
    r,c=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    ray=torch.stack(((c+.5-w/2)/f,(h/2-r-.5)/f,-torch.ones_like(c)),-1)
    points=rendered[...,3:4].float()*ray
    slots=(label-1).clamp(min=0)
    # Map current camera-space rays through the visible rigid link.
    transform=torch.linalg.inv(gpu(mats))@gpu(view)[:,None]
    link=transform[torch.arange(n,device='cuda')[:,None,None],slots]
    local=(link[...,:3,:3]@points[...,None]).squeeze(-1)+link[...,:3,3]
    valid=label>0
    matched=torch.zeros_like(valid)
    coverage=[]
    for k in [idx]+[i for i in range(3) if i!=idx]:
        transfer=torch.linalg.inv(gpu(cal['eye'][k]))@gpu(cal['poses'])
        xform=transfer[slots]
        src=(xform[...,:3,:3]@local[...,None]).squeeze(-1)+xform[...,:3,3]
        d=-src[...,2]
        x=(w/2+src[...,0]*float(cal['K'][k,0,0])/d.clamp_min(.001)).floor().long()
        y=(h/2-src[...,1]*float(cal['K'][k,1,1])/d.clamp_min(.001)).floor().long()
        ok=valid&~matched&(d>.005)&(x>=0)&(x<w)&(y>=0)&(y<h)
        x=x.clamp(0,w-1);y=y.clamp(0,h-1)
        ok&=(gpu(cal['z'][k])[y,x]-d).abs()<.005
        dst=torch.where(ok[...,None],torch.as_tensor(cal['rgb'][k],device='cuda')[y,x],dst)
        matched|=ok
        coverage.append(float(matched[1:].sum()/valid[1:].sum().clamp_min(1)))
    warp=dst.cpu().numpy()
    outputs[side+'_warp']=warp
    stats['observed_ratio']=coverage
    stats['warp']=metrics(warp,truth,real)
    print(side,'cumulative coverage',coverage,flush=True)


    # GBuffer -1 skips lighting. Compare two sources of colour, holding
    # geometry, background and visible calibrated pixels unchanged.
    import json
    root=Path(sys.argv[2])
    names=json.loads((root/'capture.json').read_text())['links']
    is_robot=gpu([not (k.startswith('link_') or 'mouse' in k) for k in names]).bool()
    arm=valid & is_robot[slots]
    v_arm=is_robot[live.v_link.long()]
    old=live.v_col.clone()
    colors=old.clone()
    probs={}
    for key,base in [('relit',old),('original',mesh)]:
        colors[v_arm,:3]=base[v_arm,:3].clamp(0,1).pow(2.2)
        colors[v_arm,3]=mesh[v_arm,3]
        live.v_col.copy_(colors)
        lit=live.render(poses,cams,indices,False).clone()
        probs[key]=torch.where((arm & ~matched)[...,None],lit,dst)
        if key=='original':probs['allarm']=torch.where(arm[...,None],lit,dst)
    live.v_col.copy_(old)
    target=np.stack([p[f'z{idx}']for p in repeats])
    front=(target+.003 < depth/100.)[1:]
    raster=valid.cpu().numpy()[1:]
    both=front & raster
    err=abs(target[1:]-rendered[...,3].cpu().numpy()[1:])
    diag={'iou':float(both.sum()/max(1,(front|raster).sum())),
          'depth_med_mm':float(np.median(err[both])*1000),
          'depth_le5':float(np.mean(err[both]<.005)),
          'arm_seen':float((arm&matched)[1:].sum()/arm[1:].sum().clamp_min(1))}
    out={}
    for k,v in dict(warp=dst,**probs).items():
        img=v.cpu().numpy()
        aa=arm[1:].cpu().numpy()
        res=abs(img[1:].astype('f')-truth[1:])
        diag[k]=[float(res.mean()),float(res[aa].mean()) if aa.any()else None]
        out[k]=img
    stats['diagnosis']=diag
    np.savez(root/f'{side}-lit.npz',**out)

if __name__=='__main__':
    import sim_twin_rt, json
    root=Path(sys.argv[2])
    if sys.argv[1]=='render':
        from functools import partial
        import sim_surface
        with np.load(root/'f0.npz')as d:cal=dict(d)
        sim_surface.test=partial(apply,cal)
        sim_twin_rt.render(root)
        tagged=dict(np.load(root/'compact.npz'))
        for side in sim_twin_rt.SIDES:
            with np.load(root/f'{side}-lit.npz')as f:
                for old,new in [('paint','original'),('raw','relit'),('clean','allarm')]:
                    tagged[side+'_'+old]=f[new]
        np.savez(root/'compact.npz',**tagged)
    else:
        sim_twin_rt.predict(root)
        def translate(x):
            return x.replace('paint','original').replace('raw','relit').replace('clean','allarm')
        stats={translate(k):v for k,v in json.loads((root/'compact-actions.json').read_bytes()).items()}
        (root/'lighting-actions.json').write_text(json.dumps(stats))
