"""Check whether different symbols are requested after identical Ora inputs. No model training."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys
import numpy as np
import torch
from orapolicy import Inputs

def key(feed):
    h=hashlib.sha256()
    for k in sorted(feed):
        if feed[k] is None:continue
        t=feed[k].detach().cpu().contiguous()
        h.update(k.encode());h.update(str(t.shape).encode());h.update(str(t.dtype).encode());h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.digest()
def check(weights,folders):
    adapter=Inputs(weights)
    seen={};counts=Counter();runs=[];conflicts=0
    for folder in folders:
        m=json.loads((folder/'result.json').read_bytes())
        assert m['stable'] and m['live_views'] and m['success'] and m['model']=='none'
        data=np.load(folder/'labels.npz',allow_pickle=False)
        y=data['ids'];x=data['images'];tcp=data['states']
        assert x.shape[0]==len(y)==len(tcp) and y.shape[1]==5
        stateonly=set();full=set()
        for images,q,ids in zip(x,tcp,y):
            feed=adapter.encode(images,q,m['bank_text'])
            stateonly.add(key({'input_ids':feed['input_ids']}))
            sig=key(feed)
            full.add(sig)
            for j,target in enumerate(ids):
                counts[int(target)]+=1
                k=(sig,*ids[:j].tolist())
                if k in seen and seen[k]!=int(target):conflicts+=1
                seen[k]=int(target)
        runs.append(dict(seed=m['seed'],observations=len(y),unique_full_state_image=len(full),
                     unique_token_ids_without_pixels=len(stateonly),symbols=int(y.size)))
    return dict(episodes=runs,total_symbols=sum(counts.values()),distinct_labels=len(counts),
                unique_causal_inputs=len(seen),conflicting_targets=conflicts)
if __name__=='__main__':
    answer=check(Path(sys.argv[1]),list(map(Path,sys.argv[3:])))
    print(answer,flush=True)
    Path(sys.argv[2]).write_text(json.dumps(answer,indent=2))
