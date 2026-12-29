"""Offline, independent 6-field audit on all five native panels. Use X environment on CPU."""
from pathlib import Path
import hashlib,json,os,sys,time
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
from infer185 import BASE,sparse,decode
from xmodel import Engine,features,encode
from xdata import FK
import torch
H=BASE.parents[2]
read=lambda p:json.loads(p.read_bytes())

def examples():
    ref=H/'joint/scores/180000'
    hold=read(BASE.parent/'holdout.json')
    for t in range(5):
        root=H/'native186/scores'/str(t)
        scenes=read(root/'native.json')['cases']
        assert len({r['seed']for r in scenes})==len(scenes)==48
        for item in scenes:
            seed=item['seed']
            src=ref/str(t)/'5'/str(seed)
            x=root/'5'/str(seed)
            gold=read(src/'result.json')
            info=read(x/'result.json')
            assert gold['text']==info['text'] and gold['seed']==seed and gold['steps']>=80
            yield t,seed,src,x,info,seed in hold[t]['after'],bool(gold['success'])

def metrics(y,target):
    pose=decode(y[:,79,:]).reshape(7,2,8)
    a=[]
    for i in range(2):
        t=target[i]
        pos=np.linalg.norm(pose[:,i,:3]-t[:3],axis=1)*1000
        ang=np.rad2deg((Rotation.from_quat(pose[:,i,3:7])*Rotation.from_quat(t[3:7]).inv()).magnitude())
        gap=np.abs(1-y[:,79,i*10+9]-t[7])
        wrong=(pose[:,i,7]>0)!=(t[7]>=.5)
        for j,values in enumerate([pos,ang,gap,wrong]):
            row=1+i*3+min(j,2)
            a.append([float(values[0]),float(values[row])])
    return a

def main(mode):
    assert mode in ('test','final','reference','mid')
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_available()
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    fk=FK(BASE/'kinematics.npz')
    if mode=='final':
        d=BASE/'run'
        while not (d/'done.json').is_file():time.sleep(15)
        assert read(d/'done.json')['step']==50000
    elif mode=='mid':
        d=BASE/'run'
        while read(d/'latest.json')['step']<30000:time.sleep(15)
    else:d=BASE/'extension-base'
    at=30000 if mode=='mid' else read(d/'latest.json')['step']
    ckpt=d/f'step-{at:06d}.pt'
    rev=hashlib.sha256()
    with ckpt.open('rb') as f:
        for block in iter(lambda:f.read(8388608),b''):rev.update(block)
    out=BASE/'isolated-fields'/f'{at}-{mode}'
    out.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    engine=Engine(BASE/'base',ckpt,device='cpu')
    assert engine.step==at
    print('loaded',at,round(time.monotonic()-t0,2),flush=True)
    rows=[]
    for t,seed,src,x,info,fresh,passed in examples():
        if mode=='test' and len(rows)>t:continue
        with np.load(src/'tape.npz')as z:q=z['commands'][79]
        with np.load(x/'tape.npz')as z:rgb,ee=z['images'][0],z['inputs16'][0]
        target=fk.ee(q[None,:]).reshape(2,8)
        target[:,7]=np.clip(target[:,7],0,1)
        enc=encode(target.reshape(1,16)).reshape(2,10)
        entries=[sparse(fk,[])]
        for hand,name in enumerate(('left','right')):
            for kw in [dict(xyz=enc[hand,:3]),dict(rot6d=enc[hand,3:9]),dict(opening=float(target[hand,7]))]:
                entries.append(sparse(fk,[dict(arm=name,slot=80,**kw)]))
        g,m=map(np.stack,zip(*entries))
        assert m.sum((1,2)).tolist()==[0,3,6,1,3,6,1]
        nonce=int.from_bytes(hashlib.sha256(f"{info['task']}:{seed}:1".encode()).digest()[:8],"big")%(2**63-1)
        noise=torch.randn(1,160,20,generator=torch.Generator().manual_seed(nonce)).numpy()
        with torch.inference_mode():
            b=engine.proc([Image.fromarray(v) for v in rgb],'Style: normal. '+info['text'])
            ctx=features(engine.base,b['input_ids'],b['image_input'])
            y=engine.from_features(tuple(x.expand(7,-1,-1) for x in ctx),np.repeat(ee.reshape(1,16),7,0),
                np.repeat(noise,7,0),g,m)
        assert np.isfinite(y).all()
        rows.append(dict(task=t,seed=seed,outside_pool=fresh,source_success=passed,
                 targets=target.tolist(),errors=metrics(y,target)))
        np.savez_compressed(out/f'{t}-{seed}.npz',raw=y)
        if len(rows)%12==1:print(len(rows),round(time.monotonic()-t0,2),flush=True)
    assert len(rows)==(5 if mode=='test' else 240)
    groups={}
    for key in ('all','source_success','outside_pool',0,1,2,3,4):
        ss=[r for r in rows if key=='all' or (r['task']==key if isinstance(key,int) else r[key])]
        if not ss:continue
        a=np.array([r['errors']for r in ss]).reshape(-1,4,2)
        groups[str(key)]=dict(scenes=len(ss),median_free_guided=np.median(a[:,:3],axis=0).tolist(),
            better=(a[:,:3,1]<a[:,:3,0]).sum(0).tolist(),wrong_direction=a[:,3].sum(0).tolist())
    result=dict(ckpt_sha256=rev.hexdigest(),step=at,slot=80,groups=groups,
        outputs=7*len(rows),seconds=time.monotonic()-t0,units=['mm','degrees','opening'])
    (out/'rows.json').write_text(json.dumps(rows,allow_nan=False))
    (out/'summary.json').write_text(json.dumps(result,allow_nan=False))
    print('done',len(rows),groups['all'],flush=True)

if __name__=='__main__':main(sys.argv[1])
