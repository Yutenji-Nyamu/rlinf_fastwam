"""Round trip only. Decoded demonstrations never count as policy rollouts."""
from pathlib import Path
import json,sys
import numpy as np
from oracodec import relative,recover,OraCodec
from arm183 import load,poses,project
def resample(x,clock):
    return np.stack([np.interp(clock,np.arange(len(x)),y)for y in x.T],1)
def run(weights,ref,dst):
    dst.mkdir(exist_ok=True)
    codec=OraCodec(weights)
    result=[]
    for file in sorted(ref.glob('*-reference.npz')):
        z=np.load(file)
        key=file.name.split('-')[0]
        arms=load(ref/(key+'-kin.npz'))
        q=np.vstack((z['diagnostic'][0,:14],z['q']))
        q0=q[0]
        predicted=np.stack([poses(arms,np.r_[a[14:20],a[6],a[20:26],a[13]])for a in z['diagnostic']])
        error=np.linalg.norm(predicted[...,:3]-z['tcp'][...,:3],axis=2)
        print('robot',key,'FK check mm',round(float(error.max()*1000),5))
        assert error.max()<.0001
        for scale in [1.,50/30,.5]:
            # Relative commands share the measured state at the preceding observation.
            ix=np.arange(1.,len(q)+5*scale,scale)
            ix=ix[:int(np.ceil((len(q)-1)/(scale*5)))*5]
            n=len(ix)//5
            command=resample(q,ix)
            target=np.stack([poses(arms,a) for a in command]).reshape(n,5,2,8)
            anchor=z['tcp'][np.clip(np.rint(ix[::5]-scale*5).astype(int),0,len(q)-1)][:,None]
            data=relative(anchor,target)
            ids=codec.encode(data)
            x=codec.decode(ids)
            decoded=recover(anchor,x)
            diff=np.linalg.norm(decoded[...,:3]-target[...,:3],axis=-1)*1e3
            for edition in (['ik','fsq','binary'] if scale==1 else ['fsq','binary']):
                pose=target if edition=='ik' else decoded
                route=pose.reshape(n*5,2,8).copy()
                if edition=='binary':
                    route[:,:,7]=np.where(route[:,:,7]>.5,1.,0.)
                ctrl,err=project(arms,q0,route)
                info=dict(seed=int(key),n=n,scale=scale,kind=edition,ik_p95_mm=round(float(np.quantile(err[...,0],.95)*1e3),4),
                    fsq_mm=np.quantile(diff,[.5,.9,.95,1]).round(2).tolist(),grip_flips=int(((decoded[...,7]>.5)!=(target[...,7]>.5)).sum()))
                result.append(info)
                tag=f'{key}_{scale:.2f}_{edition}'
                np.savez_compressed(dst/(tag+'.npz'),positions=ctrl,source=command,ids=ids,clock=ix,errors=err)
                if edition=='fsq':print(info)
    (dst/'metrics.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
