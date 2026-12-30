"""Same X186 endpoint, training masks vs inference masks, response by block; CPU only."""
from exposure import *
import torch
from evalfollow import decode,metrics
from xmodel import Engine,features
from contextlib import ExitStack

@torch.inference_mode()
def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    torch.set_num_threads(6);torch.set_num_interop_threads(1)
    w=Windows();fk=FK();img=Frames()
    bank={r['name']:r for r in read(D/'eval/step-050000/follow/report.json')['rows']}
    records={r['name']:r for r in read(folder/'exposure.json')['rows']}
    engine=Engine(D/'base',D/'run/step-050000.pt','cpu')
    net=engine.net
    t=net.tr
    print('starting',net.mask_proj.weight.norm(dim=0).tolist())
    fixed=torch.randn(1,160,20,generator=torch.Generator().manual_seed(143)).numpy()
    seen=Counter();out=[]
    prompt_tokens=engine.proc.encode_language(read(D/'prompts.json'))['input_ids']
    for ref,j,arm,rgb,state,paths in cases('joint'):
        row=records[ref['name']]
        group=ref['stage'][0]+'-'+ref['stage'].split('-')[-1]
        if seen[group]>=2 or bank[ref['name']]['hand']['mm']['target_gap']<30:continue
        if not all(b['mandatory'] and b['draws'] for b in row['branches']):continue
        seen[group]+=1
        batch=engine.proc([Image.fromarray(v) for v in rgb],ref['text'])
        ctx=features(engine.base,batch['input_ids'],batch['image_input'])
        masks=[];entries=[];branches=[]
        h=arm.start//7;col=h*10;sl=slice(col,col+9)
        info=dict(name=ref['name'],stage=ref['stage'],slot=j+1)
        for u,b in enumerate(row['branches']):
            k=b['k']
            pix,token=img[k]
            pix=((torch.from_numpy(pix).float()/255.-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])).permute(0,3,1,2)
            pe=float((pix-batch['image_input'][0]).abs().max())
            assert torch.equal(prompt_tokens[token],batch['input_ids'][0])
            coord=np.argwhere(w.draws==k)[0]
            step,idx=map(int,coord)
            ids,st,act,mask,valid=w.batch(step,idx%2)
            ii=idx//2
            assert ids[ii]==k and mask[ii,j,sl].all()
            g,bits=sparse(fk,[dict(slot=j+1,offset=arm.start,values=paths[u][j,arm])])
            assert np.array_equal(act[ii,j,sl],g[j,sl]) and np.array_equal(st[ii],encode(fk.ee(state)))
            branches.append((act[ii],mask[ii],g,bits))
            entries.append(dict(step=step+1,rank=idx%2,nvalues=int(mask[ii].sum()),pixel_peak=pe))
        info['draws']=entries
        (a,m,g,bits),(a1,m1,g1,bits1)=branches
        assert np.array_equal(bits,bits1)
        pairs=[];labels=[]
        def add(tag,p0,p1,m0,m1):
            labels.append(tag);pairs.extend([(p0,m0),(p1,m1)])
        add('one',g,g1,bits,bits)
        add('actual',a,a1,m,m1)
        swapped=a.copy();swapped[j,sl]=a1[j,sl]
        add('swap',a,swapped,m,m)
        xyz=bits.copy();xyz[j,col+3:col+9]=0
        add('xyz',g,g1,xyz,xyz)
        rot=bits.copy();rot[j,col:col+3]=0
        add('rot',g,g1,rot,rot)
        add('full',a,a1,np.ones_like(bits),np.ones_like(bits))
        labels.append('free');pairs.extend([(np.zeros_like(g),np.zeros_like(bits))]*2)
        gv,bv=map(np.stack,zip(*pairs))
        n=len(pairs)
        traces=[]
        def record(layer,args,y):
            selected=y[:2,j].float()
            delta=(selected[1]-selected[0]).norm().item()
            norm=selected.norm(dim=1).mean().item()
            traces.append(dict(delta=delta,magnitude=norm,ratio=delta/max(norm,1e-10)))
        with ExitStack() as stack:
            for blk in (t.action_encoder,*t.blocks,t.norm,t.action_decoder):
                stack.callback(blk.register_forward_hook(record).remove)
            pred=engine.from_features(tuple(v.expand(n,-1,-1)for v in ctx),np.repeat(fk.ee(state).reshape(1,16),n,0),np.repeat(fixed,n,0),gv,bv)
        decoded=decode(pred).reshape(n,160,16)
        truth={k:fk.ee(paths[k])for k in [0,1]}
        info['layers']=traces
        info['scores']={}
        for i,tag in enumerate(labels):
            item=metrics(ref,j,truth,{u:decoded[i*2+u]for u in [0,1]})['hand']['mm']
            info['scores'][tag]=item
        info['pose_input_gap']=float(np.linalg.norm((g-g1)[j,sl]))
        info['same_pose_different_mask_a_error']=float(np.abs(pred[0]-pred[2]).max())
        out.append(info)
        print(len(out),ref['name'],round(item['target_gap'],1),[round(v['predicted_gap'],3)for v in info['scores'].values()],flush=True)
        (folder/'intervention.json').write_text(json.dumps(out,allow_nan=False))
    print('done',len(out))
if __name__=='__main__':main()
