"""Assemble an offline control viewer. Read the original images and project both joint targets and realized tool locations."""
import json
from pathlib import Path
import sys
import numpy as np


def fk(params, q):
    # Batched version of planner119.Arm.fk for the position of the TCP.
    a,b = np.asarray(params['anchors']),np.asarray(params['axes'])
    x = np.asarray(params['tip'])[:3,3]
    for i in reversed(range(6)):
        theta=(q[:,i]-params['q0'][i])[:,None]
        v=x-a[i]
        x=a[i]+v*np.cos(theta)+np.cross(b[i],v)*np.sin(theta)+np.sum(v*b[i],axis=-1,keepdims=True)*b[i]*(1-np.cos(theta))
    return x


def build(recording,images,params):
    z=np.load(recording,allow_pickle=False)
    meta=json.loads(str(z['meta']))
    cam=meta['camera']
    assert cam['width']==320 and cam['height']==240
    def proj(x):
        q=np.c_[x,np.ones(len(x))]@np.array(cam['extrinsic_cv']).T@np.array(cam['intrinsic_K']).T
        assert (q[:,2]>0).all()
        return np.round(q[:,:2]/q[:,2:],3).tolist()
    out={}
    for s,k1,k2,t,kind in [(553,0,4,0,'wrist'),(1519,2,3,0,'shift'),(563,2,4,200,'pos'),
                             (1873,0,4,200,'drawer'),(1258,0,4,200,'pos'),(61,0,4,200,'pos'),
                             (1176,0,4,0,'wrist'),(1008,0,4,0,'wrist'),(281,0,4,0,'wrist')]:
        panels=[]
        for k in [k1,k2]:
            name=f'{s}_{k}'
            m=meta[name]
            assert np.max(np.abs(fk(params,np.array([m['q']]))-m['tcp']['left']))<.0001
            target=z['u'+name][t:t+50]
            a=z[name][t:t+50]
            assert len(a)==50
            goals=[]
            for tick,r,q in m['goals']:
                if t<tick<=t+50 and r in ('approach','pick','lift','place'):
                    assert np.max(abs(target[tick-t-1,:6]-q))<1e-5
                    goals.append([tick,r,*proj(fk(params,np.array([q])))[0]])
            obs=next(x for x in images[str(s)] if x['k']==k)
            assert bool(obs['win'])==bool(m['win'])
            outvals={'wrist':np.degrees(target[:,5]),'shift':1000*np.linalg.norm(a[:,1:3]-m['origin'][0][:2],axis=1),
                     'pos':1000*(a[:,1]-a[:,4]),'drawer':1000*(m['origin'][1][1]-a[:,5])}
            panels.append(dict(k=k,win=m['win'],image=obs['frames'][str(t)],final=obs['final'],goals=goals,
                    cmd=proj(fk(params,target)),act=proj(a[:,7:10]),curve=outvals[kind].astype(float).round(2).tolist()))
        out[s]=dict(t=t,kind=kind,panels=panels)
    return out


if __name__=='__main__':
    # Pass collect137 output (decoded), gallery136 JSON, left-arm kinematic calibration and HTML destination.
    data=build(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_bytes()),json.loads(Path(sys.argv[3]).read_bytes()))
    page=Path(__file__).with_name('gallery137.template.html').read_text(encoding='utf8')
    Path(sys.argv[4]).write_text(page.replace('__DATA__',json.dumps(data,separators=(',',':'))),encoding='utf8')
