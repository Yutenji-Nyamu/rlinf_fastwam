"""Controller validation only. Uses a supplied scene calibration, never for scoring models."""
from pathlib import Path
import sys,numpy as np
from arm183 import load
from tools183 import *
def run(data,seed,dx=0,dz=0,speed=1):
    arms=load(data/'paired'/(str(seed)+'-kin.npz'))
    vals=np.load(data/'inputs'/(str(seed)+'-diag.npy'))
    q=vals[:14].reshape(2,7)
    obj=vals[-8:-5];hole=vals[-5:-2]
    i=int(obj[0]>0);j=1-i
    handle=hole+np.array([dx,-.08,.110])
    top=obj+np.array([0.,0.,.012+dz])
    place=hole+np.array([0.,-.15,.12])
    out=[]
    for name,id,x,rot,grip,path in [
        ('above',i,top+[0,0,.10],link(90),1,'swing'),
        ('pick',i,top,link(90),1,'auto'),
        ('close',i,None,None,0,'auto'),
        ('prehandle',j,handle-[0,.06,0],link(0,0,-90),1,'swing'),
        ('handle',j,handle,link(0,0,-90),1,'auto'),
        ('grasp',j,None,None,0,'auto'),
        ('pull',j,handle-[0,.16,0],link(0,0,-90),0,'auto'),
        ('lift',i,top+[0,0,.17],link(90),0,'auto'),
        ('over',i,place+[0,0,.021],link(90),0,'auto'),
        ('down',i,place,link(90),0,'auto'),
        ('release',i,None,None,1,'auto')]:
        r=route(arms[id],q[id],x,rot,grip,path,speed)
        seq=merge(q,{id:r},3)
        out.append(seq);q=seq[-1].reshape(2,7)
        if dx==dz==0 and speed==1:print(name,id,len(r),q[id].round(3))
    return np.concatenate(out)
if __name__=='__main__':
    data=Path(sys.argv[1]);seed=int(sys.argv[2])
    dest=data/'toolcheck';dest.mkdir(exist_ok=True)
    for i,(dx,dz,speed) in enumerate([(0,0,1),(-.02,0,1),(0,-.008,.8),(-.02,-.005,.7),(0,0,.6),(-.025,.002,.9)]):
        try:
            p=run(data,seed,dx,dz,speed);print(seed,i,p.shape)
            np.savez(dest/f'{seed}_toolb{i}.npz',positions=p)
        except Exception as ex:print('error',seed,i,ex)
