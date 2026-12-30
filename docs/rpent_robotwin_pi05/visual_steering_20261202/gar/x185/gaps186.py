"""Counterfactual CPU checks of goal sensitivity, with identical images, initial state and noise."""
import os,sys,json,time,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from PIL import Image
L=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(L))
from evalfollow import cases,BASE,sparse,decode,metrics
from xmodel import Engine,features
from xdata import FK

def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    ckpt=BASE/'run/step-050000.pt'
    records=BASE/'eval/step-050000/follow'
    official=json.loads((records/'report.json').read_bytes())
    assert official['revision']==hashlib.sha256(ckpt.read_bytes()).hexdigest()
    engine=Engine(BASE/'base',ckpt,device='cpu')
    fk=FK(BASE/'kinematics.npz')
    fixed=torch.randn(1,160,20,generator=torch.Generator().manual_seed(143)).numpy()
    used=Counter()
    results=[]
    for ref,j,arm,rgb,state,paths in cases('joint'):
        old=official['rows'][next(i for i,r in enumerate(official['rows']) if r['name']==ref['name'])]
        if old['hand']['mm']['target_gap']<30:continue
        t=ref['stage'].split('-')[0]
        group=t+'-'+ref['stage'].split('-')[-1]
        if used[group]>=2:continue
        used[group]+=1
        nsteps=min(map(len,paths.values()))
        truth={k:fk.ee(paths[k]) for k in [0,1]}
        row=dict(name=ref['name'],stage=ref['stage'],slot=j+1,mm=old['hand']['mm']['target_gap'],official_mm=old['hand']['mm']['predicted_gap'],check={})
        for prefix in [False,True]:
            text=('Style: normal. ' if prefix else '')+ref['text']
            with torch.inference_mode():
                batch=engine.proc([Image.fromarray(v) for v in rgb],text)
                ctx=features(engine.base,batch['input_ids'],batch['image_input'])
                masks=[]
                for num in [1,5,20]:
                    ix=sorted(sorted(range(nsteps),key=lambda i:abs(i-j))[:num])
                    assert len(ix)==num
                    for u in [0,1]:
                        masks.append(sparse(fk,[dict(slot=i+1,offset=arm.start,values=paths[u][i,arm]) for i in ix]))
                g,b=map(np.stack,zip(*masks))
                assert list(b.sum((1,2)))==[9,9,45,45,180,180]
                assert np.array_equal(b[0::2],b[1::2])
                assert (np.linalg.norm(g[0::2,j]-g[1::2,j],axis=-1)>0).all()
                n=len(g)
                pred=engine.from_features(tuple(v.expand(n,-1,-1) for v in ctx),np.repeat(fk.ee(state).reshape(1,16),n,0),np.repeat(fixed,n,0),g,b)
                decoded=decode(pred).reshape(n,160,16)
                for i,num in enumerate([1,5,20]):
                    item=metrics(ref,j,truth,{u:decoded[2*i+u] for u in [0,1]})['hand']['mm']
                    row['check'][('style' if prefix else 'fixed')+str(num)]=item
        results.append(row)
        print(len(results),row['name'],round(row['mm'],2),[round(v['predicted_gap'],3)for v in row['check'].values()],flush=True)
        (Path(__file__).parent/'gaps.json').write_text(json.dumps(results,allow_nan=False))
    print('done',len(results),flush=True)
if __name__=='__main__':main()
