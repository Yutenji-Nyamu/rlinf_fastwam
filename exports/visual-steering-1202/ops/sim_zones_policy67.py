"""Localize policy sensitivity using paired, saved Dojo observations. No physics or training."""
import json
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf
import torch
from openpi.models.model import Observation
from rlinf.models.embodiment.openpi import get_model


@torch.inference_mode()
def main(formal,root,folder):
    model = get_model(OmegaConf.load(formal / "config/formal.yaml").actor.model).cuda().eval()
    model.requires_grad_(False)

    def predict(head, wrists, state, prompts, key, paired=True):
        x = dict(main_images=torch.from_numpy(head), wrist_images=torch.from_numpy(wrists),
                 states=torch.from_numpy(state), task_descriptions=prompts, extra_view_images=None)
        obs = Observation.from_dict(model.precision_processor(model.input_transform(model.obs_processor(x), transpose=False)))
        z = np.random.default_rng([20261130, key, 0]).standard_normal((len(prompts),50,32),dtype=np.float32)
        if len(prompts)==8 and paired:z[4:]=z[:4]
        output = model.sample_actions(obs, noise=torch.from_numpy(z).cuda(), mode="eval", compute_values=False)
        act = model.output_transform({"actions": output["actions"], "state": obs.state})["actions"]
        return act.detach().float().cpu().numpy()



    from pathlib import Path
    a=root.parent/'accel60'
    p=root.parent/'accel65'
    def get(src,idx,extra=""):
        w=src/str(idx)/'case/worker'
        meta=json.loads((w/('measurement'+extra+'.json')).read_bytes())
        with np.load(w/('observations'+extra+'.npz'))as f:
            return dict(ids=meta['ids'],text=meta['prompts'],h=f['0_main_images'],w=f['0_wrist_images'],s=f['0_states'])
    def deg(x):
        return np.degrees(np.sqrt(np.mean(x[:,:,[0,1,2,3,4,5,7,8,9,10,11,12]]**2,axis=(1,2)))).tolist()
    def mae(x,y):
        return np.mean(abs(x.astype('f')-y),axis=(-3,-2,-1)).tolist()
    def call(x,offset=0,key=None):
        part=slice(offset,offset+8)
        return predict(x['h'][part],x['w'][part],x['s'][part],x['text'][part],x['ids'][offset] if key is None else key,False)
    def check(x,y,b):
        assert x['ids']==y['ids'] and x['text']==y['text']
        part=slice(b,b+8)
        return dict(head=mae(x['h'][part],y['h'][part]),wrist=mae(x['w'][part],y['w'][part]),
                    state=float(np.max(abs(x['s'][part]-y['s'][part]))))
    for tick in (600,550):
        d=dict(np.load(folder/f'input{tick}.npz'))
        masks=dict(np.load(root/f'zone{tick}.npz'))
        native=d['main'][7]
        synthetic=np.load(p/f'filtered-uv-{tick}.npy')
        def respond(im,key=tick):
            return predict(np.repeat(im[None],8,axis=0),np.repeat(d['wrists'][7:8],8,axis=0),
                           np.repeat(d['state'][7:8],8,axis=0),[d['labels'][7].item()]*8,key,False)
        ref=respond(native)
        def evaluate(im):
            delta=respond(im)-ref
            return dict(deg=deg(delta),left=np.degrees(np.sqrt(np.mean(delta[:,:,:6]**2,axis=(1,2)))).tolist(),
                    right=np.degrees(np.sqrt(np.mean(delta[:,:,7:13]**2,axis=(1,2)))).tolist(),
                    joint=np.degrees(np.max(abs(delta[3]),axis=0)).tolist())
        results={'synthetic':evaluate(synthetic),'ref':evaluate(native)}
        for k,mask in masks.items():
            if not mask.any():continue
            results[k]=dict(n=int(mask.sum()),insert=evaluate(np.where(mask[...,None],synthetic,native)),
                              repair=evaluate(np.where(mask[...,None],native,synthetic)))
        initial=dict(np.load(folder/'input0.npz'))
        # Two layouts in one process. Copy only currently visible, unmoved object pixels.
        first=initial['main'][7]
        pose0=initial['physics7']
        trial=synthetic.copy()
        for j in range(1,5):
            left,right=pose0[j],d['physics7'][j]
            if np.linalg.norm(left[:3]-right[:3])<.003 and abs(left[3:]@right[3:])>.998:
                m=masks[f'bottle{j}']
                trial[m]=first[m]
        results['fixed']=evaluate(trial)
        np.save(root/f'fixed{tick}.npy',trial)
        local=trial.copy()
        # Object behind the table cannot paint a pixel on the table.
        y,x=np.indices(native.shape[:2])
        desk=(y>=82)&(y<417)&(x>=194-(y-82)*137/335)&(x<=470+(y-82)*169/335)
        fg=masks['dustbin'].copy()
        for j in range(1,5):
            if d['physics7'][j,2] < min(pose0[1:5,2])-.12:fg|=masks[f'bottle{j}']
        visible=desk & fg
        local[visible]=first[visible]
        results['desk']=evaluate(local)
        np.save(root/f'desk{tick}.npy',local)
        if tick==600:
            for j in range(3):
                for i in range(4):
                    mask=np.zeros(native.shape[:2],bool)
                    mask[j*160:(j+1)*160,i*160:(i+1)*160]=True
                    results[f'y{j}x{i}']=dict(insert=evaluate(np.where(mask[...,None],synthetic,native)),
                                                repair=evaluate(np.where(mask[...,None],native,synthetic)))
        (root/f'ablation{tick}.json').write_text(json.dumps(results))
        print('step',tick,'complete',flush=True)
    findings=[]
    for k,n in [('DG',6),('DE',7)]:
        for i in range(n):
            try:
                r=i%(2 if k=='DE' else 4)
                ref=get(a/k/'repeat',r)
                x=get(root/k,i)
                # Compare two independent workers of the same layout, independent of reset survival.
                y=get(root/k,i%(2 if k=='DE' else 4))
                for b in range(0,len(x['ids']),8):
                    original=call(ref,b)
                    u=call(dict(x,s=ref['s']),b)
                    v=call(dict(y,s=ref['s']),b)
                    row=dict(case=k,i=i,off=b,r1=check(ref,x,b),r2=check(ref,y,b),d1=deg(u-original),d2=deg(v-original),pair=deg(v-u))
                    if i in (4,5):
                        # Compare post-reset policy inputs at the archived prompt, noise and state.
                        row['direct']=check(x,y,b)
                        for label,other in [('head',dict(x,h=y['h'])),('wrist',dict(x,w=y['w']))]:
                            row['only_'+label]=deg(call(dict(other,s=ref['s']),b)-u)
                    if k=='DG' and i in (0,1,4,5):
                        for label,other in [('head',dict(x,h=y['h'])),('wrist',dict(x,w=y['w']))]:
                            row[label]=deg(call(dict(other,s=ref['s']),b)-u)
                    findings.append(row)
                    (root/'resets.json').write_text(json.dumps(findings))
            except Exception:
                import traceback
                traceback.print_exc()
if __name__=='__main__':
    d=Path(sys.argv[2])
    main(Path(sys.argv[1]),d,d.parent/'accel61/policy3/0/case/worker')
