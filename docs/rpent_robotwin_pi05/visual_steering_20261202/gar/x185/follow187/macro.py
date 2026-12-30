"""Retest the drawer order forks using the currently sampled mandatory target of each branch."""
from exposure import *
import torch
from evalfollow import decode,metrics
from xmodel import Engine,features
@torch.inference_mode()
def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    torch.set_num_threads(5);torch.set_num_interop_threads(1)
    w=Windows();fk=FK()
    bank={r['name']:r for r in read(D/'eval/step-050000/follow/report.json')['rows']}
    records={r['name']:r for r in read(folder/'exposure.json')['rows']}
    engine=Engine(D/'base',D/'run/step-050000.pt','cpu')
    fixed=torch.randn(1,160,20,generator=torch.Generator().manual_seed(143)).numpy()
    out=[]
    for ref,j,arm,rgb,state,paths in cases('joint'):
        if not ref['name'].startswith('macro-'):continue
        entries=[];conditions=[]
        for u,br in enumerate(records[ref['name']]['branches']):
            k=br['k']
            step,col=np.argwhere(w.catalog[k]==2)[0]
            assert col<2 and len(paths[u])>step
            entries.append(dict(slot=int(step+1),hand=int(col),draws=br['draws']))
            mask=np.zeros((160,20),bool)
            mask[step,col*10:col*10+9]=True
            g=np.zeros((160,20),np.float32)
            g[step]=w.action[w.starts[k]+step]
            assert np.array_equal(encode(fk.ee(paths[u][step]))[mask[step]],g[step][mask[step]])
            conditions.append((g,mask))
        g,b=map(np.stack,zip(*conditions))
        batch=engine.proc([Image.fromarray(v) for v in rgb],ref['text'])
        ctx=features(engine.base,batch['input_ids'],batch['image_input'])
        y=engine.from_features(tuple(x.expand(2,-1,-1)for x in ctx),np.repeat(fk.ee(state).reshape(1,16),2,0),np.repeat(fixed,2,0),g,b)
        y=decode(y).reshape(2,160,16)
        item=metrics(ref,j,{u:fk.ee(paths[u])for u in (0,1)},dict(enumerate(y)))['hand']['mm']
        old=bank[ref['name']]['hand']['mm']
        row=dict(name=ref['name'],stage=ref['stage'],slot=j+1,hand=arm.start//7,training=entries,original=old,rescored=item)
        out.append(row)
        print(len(out),row['name'],round(old['target_gain'],3),round(item['target_gain'],3),flush=True)
        (folder/'macro.json').write_text(json.dumps(out,allow_nan=False))
    print('done',len(out))
if __name__=='__main__':main()
