"""With fixed branch masks, ask how much coordinate information survives the direct decoder."""
from pathlib import Path
import sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'xlong186/follow187'))
from exposure import *
from xmodel import Engine,features
from evalfollow import decode,metrics
import torch
@torch.inference_mode()
def main():
    torch.set_num_threads(5)
    fk=FK()
    engine=Engine(D/'base',D/'run/step-050000.pt','cpu')
    t=engine.net.tr
    fixed=torch.randn(1,160,20,generator=torch.Generator().manual_seed(143)).numpy()
    refs=read(D/'eval/step-050000/follow/report.json')['rows']
    names={r['name'] for r in read(folder/'intervention.json') if 'order' not in r['stage']}
    out=[]
    for ref,j,arm,rgb,state,paths in cases('joint'):
        if ref['name'] not in names:continue
        batch=engine.proc([Image.fromarray(v) for v in rgb],ref['text'])
        ctx=features(engine.base,batch['input_ids'],batch['image_input'])
        a=arm.start//7
        i=a*10
        data=[sparse(fk,[dict(slot=j+1,offset=arm.start,values=path[j,arm])]) for path in (paths[0],paths[1])]
        g,m=map(np.stack,zip(*data))
        assert np.array_equal(m[0],m[1])
        # Vary only xyz in metres, only the mask projection, and the actual input noise.
        just=g.copy();just[1,j,i+3:i+9]=g[0,j,i+3:i+9]
        arr=np.vstack((g,just,g,g))
        bits=np.tile(m,(4,1,1))
        noise=np.repeat(fixed,8,0);noise[6:]=0
        trace={}
        def layer(name):
            def f(_,args,y):
                v=y[:2,j].float()
                trace[name]=float((v[1]-v[0]).norm()/v.norm(dim=1).mean().clamp_min(1e-7))
            return f
        def mute(_,args,y):
            z=y.clone();z[4:6]=0
            return z
        hooks=[engine.net.mask_proj.register_forward_hook(mute)]
        for key,mod in [('encoder',t.action_encoder),('first',t.blocks[0]),('middle',t.blocks[11]),('last',t.blocks[23]),('norm',t.norm)]:
            hooks.append(mod.register_forward_hook(layer(key)))
        try:
            y=engine.from_features(tuple(x.expand(8,-1,-1)for x in ctx),np.repeat(fk.ee(state).reshape(1,16),8,0),noise,arr,bits)
        finally:
            for handle in hooks:handle.remove()
        y=decode(y).reshape(8,160,16)
        row=dict(name=ref['name'],stage=ref['stage'],trace=trace)
        for n,k in enumerate(['normal','xyz_only_change','no_mask_embed','zero_noise']):
            row[k]=metrics(ref,j,{u:fk.ee(paths[u])for u in (0,1)},{0:y[n*2],1:y[n*2+1]})['hand']['mm']
        out.append(row)
        print(ref['name'],row['normal']['target_gain'],flush=True)
        (R/'layers187.json').write_text(json.dumps(out,allow_nan=False))
    print('total',len(out))
if __name__=='__main__':main()
