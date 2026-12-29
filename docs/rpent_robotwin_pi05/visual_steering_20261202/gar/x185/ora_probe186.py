"""CPU-only probe of real OraSim observations at four gripper events. No simulator state changes."""
import argparse
import json
from pathlib import Path
import sys
import os

def probe(base, data, history, step=12000):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    import numpy as np
    import torch
    from xdata import FK
    from xmodel import Engine
    from infer185 import predict, sparse
    from xpolicy import decode
    assert not torch.cuda.is_available()
    torch.set_num_threads(4)
    fk = FK(base/'kinematics.npz')
    net = Engine(base/'base',base/'run'/f'step-{step:06d}.pt',device='cpu')
    assert net.step == step
    with np.load(data/'reset.npz') as f:
        text = str(f['text'].item())
    with np.load(data/'rgb.npz') as f:
        frames=f['rgb']
        ids=f['index'].tolist()
    logs = {r['t']:r for r in (json.loads(x) for x in (data/'events.jsonl').read_text().splitlines())}
    rows = []
    for item in history['seed-0']['first_crossings']:
        t=item['observation']
        log=logs[t]
        g=item['goal']
        j=g['offset']
        k=g['slot']-1
        raw=g['values'][0]
        q=np.asarray(log['state'],dtype='d')
        assert t==log['observed'] and abs(log['chunk'][k][j]-raw)<1e-6
        assert abs(q[j]-item['start'])<1e-5
        dest=0. if q[j]>.75 and raw<.5 else 1.
        assert dest==0 or (q[j]<.25 and raw>.5)
        pose=fk.ee(q)
        image=frames[ids.index(t)]
        col=9 if j==6 else 19
        finger=7 if j==6 else 15
        for seed in [186,187,188]:
            batch=[]
            for goals in ([],[g],[dict(g,values=[dest])]):
                _,mask=sparse(fk,goals)
                assert mask.sum()==len(goals) and (not goals or mask[k,col])
                request=dict(noise_seed=seed,gar=dict(channel=5,goals=goals))
                batch.append((dict(req=request,text=text,ee=pose),image))
            out=predict(net,fk,batch,3)
            signal=out[:,k,col+16]
            commands=out[:,k,finger]
            assert np.array_equal(commands,1-2*(signal>.7))
            rows.append(dict(t=t,seed=seed,slot=k+1,arm='left' if j==6 else 'right',
                opening=round(raw,6),desired='open' if dest else 'close',
                closeness=signal.round(5).tolist(),
                decoded=['open' if v>0 else 'close' for v in commands]))
    return dict(source='OraSim drawer seed 0', weights=step, device='CPU float32', width=3,
        conditions=['no goal','crossing width','binary opening'], physics=False,
        matches=[sum(r['decoded'][i]==r['desired'] for r in rows) for i in range(3)],rows=rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('base','data','history','output'):
        parser.add_argument(k,type=Path)
    args=parser.parse_args()
    result=probe(args.base,args.data,json.loads(args.history.read_bytes()))
    args.output.write_text(json.dumps(result,indent=1)+'\n')
    print(result['matches'])
