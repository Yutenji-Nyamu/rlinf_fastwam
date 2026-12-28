"""Evaluate stored changes on the same physical trajectory, including its actual time offsets."""
import os,json,torch
from safetensors.torch import load_file
from torch.nn.functional import cosine_similarity
from teacher import teacher,encode,D
from source185 import batches

def test(model,n):
    root=D/f'trial-{n}'
    r=load_file(str(next(root.glob('keys-*.safetensors'))))
    y=r['feature'][::40].float()
    cpu=[]
    for key,ep,t in zip(r['key'][::40],r['episode'][::40],r['frame'][::40]):
        k=int(key)
        g=next(batches(batch=1,start=k,stop=k+1))
        assert int(ep)==g['episode'] and int(t)==int(g['frames'][0])
        cpu.append(encode(model,g['rgb'],g['K'],g['E']))
    x=torch.stack(cpu)
    def stats(a,b):
        return dict(cosine=float(cosine_similarity(a,b,dim=-1).mean()),
                    rel=float((b-a).norm()/a.norm()))
    return dict(episode=int(r['episode'][0]),keys=r['key'][::40].tolist(),
                absolute=stats(x,y),delta=stats(x.diff(dim=0),y.diff(dim=0)))
if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(8)
    model=teacher()
    out={}
    for card in (5,6):
        out[str(card)]=test(model,card)
        print(out[str(card)],flush=True)
    (D/'same185.json').write_text(json.dumps(out,indent=2))
