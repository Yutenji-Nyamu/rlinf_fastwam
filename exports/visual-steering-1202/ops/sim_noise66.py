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
    def get(src,idx):
        w=src/str(idx)/'case/worker'
        meta=json.loads((w/'measurement.json').read_bytes())
        with np.load(w/'observations.npz')as f:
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
    findings=[]
    # Execute in the original per-layout inference shape. Both scenarios
    # use the same 8 action-noise samples, no independent re-batching.
    for i in range(6):
        ref=get(a/'DG/repeat',i%4)
        sources={'short96':get(p/'DG96short',i),'short64':get(root.parent/'accel64/DG64short',i%4)}
        for k,src,j in [('native96',root/'DG96',i),('native64',a/'DG/ref',i%4)]:
            if (src/str(j)/'case/worker/observations.npz').exists():sources[k]=get(src,j)
        for off in (0,8):
            baseline=call(ref,off)
            row=dict(i=i,off=off,layout=ref['ids'][off])
            responses={}
            for k,y in sources.items():
                vals=check(ref,y,off)
                act=call(dict(y,s=ref['s']),off)
                responses[k]=act
                vals['deg']=deg(act-baseline)
                row[k]=vals
            if 'native96' in sources:row['same_width']=deg(responses['native96']-responses['short96'])
            if row['layout']==68:
                row['rerun_max']=float(abs(call(ref,off)-baseline).max())
                for name,y in sources.items():
                    row[name]['head_only']=deg(call(dict(ref,h=y['h']),off)-baseline)
                    for cam in range(2):
                        w=ref['w'].copy()
                        w[:,cam]=y['w'][:,cam]
                        row[name]['wrist'+str(cam)]=deg(call(dict(ref,w=w),off)-baseline)
                if i==0:
                    old=sources['short96']
                    row['noise']=[]
                    for key in (68,1068,2068,3068):
                        base=call(ref,key=key)
                        row['noise'].append(dict(key=key,deg=deg(call(dict(old,s=ref['s']),key=key)-base)))
                    # Cross all eight noise draws with each of two camera triplets.
                    row['broadcast']=[]
                    for lane in (1,4):
                        def same(x):
                            return {k:np.repeat(x[k][lane:lane+1],8,axis=0)for k in ['h','w','s']}
                        orig=dict(ref,**same(ref))
                        alt=dict(orig,**same(old));alt['s']=orig['s']
                        row['broadcast'].append(dict(lane=lane,deg=deg(call(alt)-call(orig))))
            findings.append(row)
            (root/'reset66.json').write_text(json.dumps(findings))
        print('compared',i,flush=True)
    late=[]
    for tick in (500,550,600):
        d=dict(np.load(folder/f'input{tick}.npz'))
        original=d['main'][7]
        proposal=np.load(p/f'filtered-uv-{tick}.npy')
        # Repeat the exact same state eight times with controlled independent noise.
        def respond(im,key):
            return predict(np.repeat(im[None],8,axis=0),np.repeat(d['wrists'][7:8],8,axis=0),
                           np.repeat(d['state'][7:8],8,axis=0),[d['labels'][7].item()]*8,key,False)
        for key in [tick,tick+10000,tick+20000,tick+30000]:
            u=respond(original,key)
            v=respond(proposal,key)
            row=dict(step=tick,key=key,deg=deg(v-u))
            if key==tick:
                row['repeat']=float(abs(respond(original,key)-u).max())
                x=np.load(folder/f'anchor{tick}.npy')[7]
                row['anchor']=float(abs(x-u[3]).max())
                for alpha in (.05,.15,.25,.5,.75,.95):
                    im=np.rint(original.astype('f')*(1-alpha)+proposal*alpha).astype('uint8')
                    row[str(alpha)]=deg(respond(im,key)-u)
                for name,test in [('left',slice(None,320)),('right',slice(320,None))]:
                    im=original.copy();im[:,test]=proposal[:,test]
                    row[name]=deg(respond(im,key)-u)
            late.append(row)
            (root/'noise66.json').write_text(json.dumps(late))
    print('finished',len(findings),len(late))
if __name__=='__main__':
    d=Path(sys.argv[2])
    main(Path(sys.argv[1]),d,d.parent/'accel61/policy3/0/case/worker')
